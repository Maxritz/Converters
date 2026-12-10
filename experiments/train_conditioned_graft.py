"""CPU FP32 graft calibration; frozen GGUF weights, document-disjoint evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import zipfile

import gguf
import jax
import jax.numpy as jnp
import numpy as np


SPLITS = {
    'fit': ['austen-emma', 'chesterton-brown', 'burgess-busterbrown', 'edgeworth-parents'],
    'validation': ['austen-persuasion', 'chesterton-ball'],
    'test': ['carroll-alice', 'bryant-stories', 'melville-moby_dick', 'shakespeare-hamlet'],
}
WIDTH = 768
LAYERS = 12
MAX_GAIN = .2


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_models(base_path, donor_path):
    base, donor = (gguf.GGUFReader(p) for p in (base_path, donor_path))
    expected = {'general.architecture': 'llama', 'llama.embedding_length': WIDTH,
                'llama.attention.head_count': 12, 'llama.attention.head_count_kv': 12,
                'llama.block_count': LAYERS, 'llama.expert_count': 2,
                'llama.expert_used_count': 2, 'llama.rope.dimension_count': 64}
    for k, v in expected.items():
        if base.fields[k].contents() != v:
            raise ValueError(f'Unsupported base {k}')
    if (donor.fields['llama.block_count'].contents() != 6
            or donor.fields['llama.embedding_length'].contents() != WIDTH):
        raise ValueError('Expected six 768-wide donor blocks')
    arrays = []
    for reader, names, layers in [(base, ('attn_norm', 'attn_q', 'attn_k', 'attn_v', 'attn_output',
                                          'ffn_norm', 'ffn_gate_inp', 'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps'), 12),
                                   (donor, ('ffn_norm', 'ffn_gate', 'ffn_up', 'ffn_down'), 6)]:
        ts = {t.name: t for t in reader.tensors}
        def read(name):
            t = ts[name + '.weight']
            x = gguf.quants.dequantize(t.data, t.tensor_type)
            if not np.isfinite(x).all():
                raise ValueError(f'Nonfinite {t.name}')
            return x
        arrays.append(tuple(jnp.array(np.stack([read(f'blk.{i}.{name}') for i in range(layers)])) for name in names))
        if reader is base:
            global_weights = tuple(jnp.array(read(name)) for name in ('token_embd', 'output_norm', 'output'))
    return (global_weights, *arrays), (base.fields['llama.attention.layer_norm_rms_epsilon'].contents(),
                                       donor.fields['llama.attention.layer_norm_rms_epsilon'].contents(),
                                       base.fields['llama.rope.freq_base'].contents())


def corpus(archive, oracle, base, tokens, sizes):
    rng = np.random.default_rng(111)
    with TemporaryDirectory() as work, zipfile.ZipFile(archive) as z:
        docs = [name for group in SPLITS.values() for name in group]
        paths = []
        for name in docs:
            path = Path(work) / name
            path.write_bytes(z.read(f'gutenberg/{name}.txt'))
            paths.append(str(path))
        r = subprocess.run([oracle, base, 'tokenize', *paths], capture_output=True, check=True)
    values = dict(zip(docs, (np.fromstring(row, sep=' ', dtype=np.int32) for row in r.stdout.decode().splitlines()), strict=True))
    batches = {}
    for split, group in SPLITS.items():
        batches[split] = []
        for name in group:
            ids = values[name]
            chunks = ids[:len(ids) // (tokens + 1) * (tokens + 1)].reshape(-1, tokens + 1)
            choices = rng.choice(len(chunks), sizes[split], replace=False)
            batches[split].append(chunks[choices])
        batches[split] = np.stack(batches[split])
    return batches


def rms(x):
    return jnp.sqrt(jnp.mean(x*x, axis=-1, keepdims=True) + 1e-8)


def make_forward(constants, mode, normalized=True):
    eps, donor_eps, rope_base = constants

    def forward(weights, params, ids, noise):
        (emb, end_norm, output), base, donor = weights
        seq = ids.shape[1]
        phase = jnp.arange(seq)[:, None] / (rope_base ** (jnp.arange(0, 64, 2) / 64))
        sin, cos = jnp.sin(phase)[None, None], jnp.cos(phase)[None, None]
        mask = jnp.arange(seq)[:, None] >= jnp.arange(seq)[None, :]

        def norm(x, w, e):
            return x * jax.lax.rsqrt(jnp.mean(x*x, axis=-1, keepdims=True) + e) * w

        def rotate(x):
            a, b = x[..., ::2], x[..., 1::2]
            return jnp.stack((a * cos - b * sin, a * sin + b * cos), axis=-1).reshape(x.shape)

        def layer(h, packed):
            i, (an, q, k, v, o, fn, router, gate, up, down) = packed
            x = norm(h, an, eps)
            def heads(w):
                return (x @ w.T).reshape(ids.shape[0], seq, 12, 64).transpose(0, 2, 1, 3)
            a, b, c = rotate(heads(q)), rotate(heads(k)), heads(v)
            logits = (a @ b.swapaxes(-2, -1)) * .125
            attended = (jax.nn.softmax(jnp.where(mask, logits, -jnp.inf), axis=-1) @ c)
            h = h + attended.transpose(0, 2, 1, 3).reshape(h.shape) @ o.T
            x = norm(h, fn, eps)
            probs = jax.nn.softmax(x @ router.T, axis=-1)
            gate_val = jnp.einsum('btd,efd->btef', x, gate)
            up_val = jnp.einsum('btd,efd->btef', x, up)
            expert = jnp.einsum('btef,edf->bted', jax.nn.silu(gate_val) * up_val, down)
            base_out = h + jnp.sum(probs[..., None] * expert, axis=-2)
            entropy = -jnp.mean(jnp.sum(probs * jnp.log(jnp.maximum(probs, 1e-20)), axis=-1))
            if mode == 'base':
                return base_out, jnp.array([0., 0., 0., 0., 0., entropy])
            dn, dg, du, dd = (w[i // 2] for w in donor)
            dx = norm(h, dn, donor_eps)
            branch = (jax.nn.silu(dx @ dg.T) * (dx @ du.T)) @ dd.T
            raw_rms = rms(branch)
            cosine = jnp.mean(jnp.mean(base_out * branch, axis=-1, keepdims=True) / (rms(base_out) * raw_rms))
            if normalized:
                branch = branch / raw_rms * rms(base_out)
            if mode == 'fixed':
                gain = params[0, 0]
            else:
                feature = noise if mode == 'noise' else base_out / rms(base_out)
                logit = params[i, -1]
                if mode in ('conditioned', 'noise'):
                    logit += jnp.sum(feature * params[i, :-1], axis=-1, keepdims=True) / np.sqrt(WIDTH)
                gain = MAX_GAIN * jax.nn.sigmoid(logit)
            result = base_out + gain * branch
            return result, jnp.array([jnp.mean(rms(base_out)), jnp.mean(raw_rms), cosine,
                                      jnp.mean(gain), jnp.mean(rms(result) - rms(base_out)), entropy])

        h, info = jax.lax.scan(layer, emb[ids], (jnp.arange(LAYERS), base))
        return norm(h, end_norm, eps) @ output.T, info
    return forward


def setup(mode, constants, normalized=True):
    fwd = make_forward(constants, mode, normalized)

    def loss(weights, p, batch, noise):
        scores, stats = fwd(weights, p, batch[:, :-1], noise)
        target = jnp.take_along_axis(scores, batch[:, 1:, None], axis=-1)[..., 0]
        return jnp.mean(jax.nn.logsumexp(scores, axis=-1) - target, axis=-1), stats

    def objective(p, weights, batch, noise):
        nll, _ = loss(weights, p, batch, noise)
        return nll.mean()
    return jax.jit(loss), jax.jit(jax.value_and_grad(objective))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'donor', 'corpus', 'oracle', 'output'):
        p.add_argument(arg)
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    p.add_argument('--tokens', type=int, default=24)
    p.add_argument('--fit-per-doc', type=int, default=24)
    p.add_argument('--validation-per-doc', type=int, default=12)
    p.add_argument('--test-per-doc', type=int, default=32)
    a = p.parse_args()
    if min(a.steps, a.tokens, a.fit_per_doc, a.validation_per_doc, a.test_per_doc) < 1 or a.tokens > 256:
        p.error('Need positive counts and at most 256 tokens')
    weights, constants = load_models(a.base, a.donor)
    data = corpus(a.corpus, a.oracle, a.base, a.tokens, dict(fit=a.fit_per_doc, validation=a.validation_per_doc, test=a.test_per_doc))
    zeros = jnp.zeros((LAYERS, WIDTH+1), dtype=jnp.float32)
    with TemporaryDirectory() as work:
        ids = data['validation'][0, 0, :-1]
        path = Path(work) / 'ids.txt'
        np.savetxt(path, ids, fmt='%d')
        native = subprocess.run([a.oracle, a.base, 'logits', str(path)], capture_output=True, check=True)
        native = np.frombuffer(native.stdout, dtype=np.float32).reshape(len(ids), -1)
    pred, _ = jax.jit(make_forward(constants, 'base'))(weights, zeros, ids[None], jnp.zeros((1, a.tokens, WIDTH)))
    pred = np.asarray(pred[0])
    agreement = float(np.mean(native.argmax(1) == pred.argmax(1)))
    reference = dict(argmax_agreement=agreement, mean_abs_logit_error=float(np.abs(native-pred).mean()),
                     max_abs_logit_error=float(np.abs(native-pred).max()))
    print('native preflight', reference, flush=True)
    if agreement < .8 or reference['mean_abs_logit_error'] > .2:
        p.error('Native sanity check failed; no training performed')
    base_forward = jax.jit(make_forward(constants, 'base'))
    fixed_forward = jax.jit(make_forward(constants, 'fixed', False))
    zero_logits, _ = fixed_forward(weights, zeros, ids[None], jnp.zeros((1, a.tokens, WIDTH)))
    base_logits, _ = base_forward(weights, zeros, ids[None], jnp.zeros((1, a.tokens, WIDTH)))
    if not np.array_equal(np.asarray(zero_logits), np.asarray(base_logits)):
        p.error('Alpha-zero reference parity failed')
    results, checkpoints = {}, {}
    # Two sequences per evaluation step; deterministic padding for an odd document count.
    def evaluate(loss, params, split, seed):
        start = time.perf_counter()
        rows, stats = [], []
        rng = np.random.default_rng(seed)
        for doc in data[split]:
            values = []
            for i in range(0, len(doc), 2):
                batch = doc[i:i+2]
                if len(batch) == 1:
                    batch = np.repeat(batch, 2, axis=0)
                noise = rng.standard_normal((2, a.tokens, WIDTH), dtype=np.float32)
                v, info = loss(weights, params, batch, noise)
                values.extend(np.asarray(v)[:min(2, len(doc)-i)].tolist())
                stats.append(np.asarray(info))
            rows.append(values)
        return dict(ce=float(np.mean(rows)), per_document=np.mean(rows, axis=1).tolist(),
                    per_sequence=rows, instrumentation=np.mean(stats, axis=0).tolist(),
                    elapsed_s=time.perf_counter()-start)

    base_loss, _ = setup('base', constants)
    fixed_loss, _ = setup('fixed', constants, False)
    fixed_norm, _ = setup('fixed', constants)
    for label, loss, params in [('base', base_loss, zeros)] + [
        (f'{label}_{alpha}', f, zeros.at[0, 0].set(alpha))
        for label, f in [('fixed', fixed_loss), ('fixed_norm', fixed_norm)] for alpha in (.025, .05)]:
        results[label] = dict(validation=evaluate(loss, params, 'validation', 900),
                              test=evaluate(loss, params, 'test', 901))
        print(label, results[label]['validation']['ce'], results[label]['test']['ce'], flush=True)
    fit = data['fit'].reshape(-1, a.tokens+1)
    for mode in ('per_layer', 'conditioned', 'noise'):
        loss, grad = setup(mode, constants)
        for seed in a.seeds:
            params = zeros.at[:, -1].set(np.log(.025 / (.2-.025)))
            rng = np.random.default_rng(seed)
            m = jnp.zeros_like(params)
            v = jnp.zeros_like(params)
            grads, fit_loss = [], []
            start = time.perf_counter()
            for step in range(1, a.steps+1):
                batch = fit[rng.choice(len(fit), 2, replace=False)]
                noise = rng.standard_normal((2, a.tokens, WIDTH), dtype=np.float32)
                value, g = grad(params, weights, batch, noise)
                m, v = .9*m + .1*g, .999*v + .001*g*g
                params -= .03 * (m / (1-.9**step)) / (jnp.sqrt(v / (1-.999**step)) + 1e-8)
                grads.append(np.linalg.norm(np.asarray(g), axis=1).tolist())
                fit_loss.append(float(value))
            label = f'{mode}_{seed}'
            checkpoints[label] = np.asarray(params)
            results[label] = dict(fit_loss=fit_loss, mean_gradient_norm_per_layer=np.mean(grads, axis=0).tolist(),
                                  training_s=time.perf_counter()-start,
                                  validation=evaluate(loss, params, 'validation', 900),
                                  test=evaluate(loss, params, 'test', 901))
            print(label, results[label]['validation']['ce'], results[label]['test']['ce'], flush=True)
    out = Path(a.output)
    np.savez_compressed(out.with_suffix('.npz'), **checkpoints)
    out.write_text(json.dumps(dict(config=vars(a), splits=SPLITS, reference=reference, alpha_zero_exact=True,
                                  hashes={k:digest(getattr(a,k)) for k in ('base','donor','corpus')},
                                  stat_columns=['base_residual_rms','donor_rms','branch_cosine','gate_mean',
                                                'residual_rms_delta','router_entropy'], results=results), indent=2))


if __name__ == '__main__':
    main()
