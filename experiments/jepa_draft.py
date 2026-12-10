"""Offline JEPA-style multi-horizon draft evaluation on local Llama GGUFs."""
import argparse
import json
from pathlib import Path
import subprocess

import gguf
import numpy as np


def collect(exe, model, prompts, steps, seed=None):
    sequences = []
    for prompt in prompts:
        command = [exe, model, prompt, str(steps), '--latent']
        if seed is not None:
            command.append(str(seed))
        run = subprocess.run(command,
                             capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(run.stderr[-4000:])
        rows = [json.loads(line) for line in run.stdout.splitlines()]
        sequences.append((np.array([r['hidden'] for r in rows], dtype='float32'),
                          np.array([r['next'] for r in rows])))
    return sequences


def fit(sequences, horizon, ridge):
    # Teacher stays frozen. Future states appear only as regression targets.
    x = np.concatenate([h[:len(h)-horizon+1] for h, _ in sequences if len(h) >= horizon])
    y = np.concatenate([h[horizon-1:] for h, _ in sequences if len(h) >= horizon])
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x, y = x - x_mean, y - y_mean
    # Dual ridge is cheaper when there are fewer trace rows than hidden units.
    if len(x) < x.shape[1]:
        kernel = x @ x.T
        kernel.flat[::len(x)+1] += ridge
        w = x.T @ np.linalg.solve(kernel, y)
    else:
        kernel = x.T @ x
        kernel.flat[::len(kernel)+1] += ridge
        w = np.linalg.solve(kernel, x.T @ y)
    return w, y_mean - x_mean @ w


def score(reference, proposals):
    matches = np.cumprod(reference == proposals, axis=1)
    return {'windows': len(matches), 'mean_accepted_prefix': float(matches.sum(axis=1).mean()),
            'mean_extra_accepted': float(matches[:, 1:].sum(axis=1).mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tracer')
    p.add_argument('model')
    p.add_argument('prompts', type=Path, help='JSON object containing disjoint train and test prompt lists')
    p.add_argument('--steps', type=int, default=24)
    p.add_argument('--block', type=int, default=3)
    p.add_argument('--ridge', type=float, default=10.)
    args = p.parse_args()
    if not 1 <= args.block <= args.steps + 1 or not np.isfinite(args.ridge) or args.ridge <= 0:
        p.error('Require 1 <= block <= steps + 1 and positive finite ridge')
    prompts = json.loads(args.prompts.read_text())
    if not prompts['train'] or not prompts['test'] or set(prompts['train']) & set(prompts['test']):
        p.error('Need nonempty disjoint prompt lists')
    reader = gguf.GGUFReader(args.model)
    if reader.fields['general.architecture'].contents() != 'llama':
        p.error('This prototype only validates the Llama final-state projection')
    tensors = {t.name: t for t in reader.tensors}
    output = tensors.get('output.weight', tensors.get('token_embd.weight'))
    if output is None or len(output.shape) != 2:
        p.error('Missing supported token readout')
    readout = gguf.quants.dequantize(output.data, output.tensor_type).astype('float32').T
    train = collect(args.tracer, args.model, prompts['train'], args.steps)
    test = collect(args.tracer, args.model, prompts['test'], args.steps)
    # Sanity-check the approximate float readout against quantized target logits.
    h = np.concatenate([x for x, _ in test])
    actual = np.concatenate([y for _, y in test])
    agreement = np.mean((h @ readout).argmax(axis=1) == actual)
    if agreement < .95:
        p.error(f'Readout disagrees with target ({agreement:.1%}); unsupported output path')
    heads = [fit(train, k, args.ridge) for k in range(2, args.block + 1)]
    reference, latent, baseline = [], [], []
    for h, tokens in test:
        if len(h) < args.block:
            continue
        n = len(h) - args.block + 1
        x = h[:n]
        reference.append(np.column_stack([tokens[k:k+n] for k in range(args.block)]))
        # The target has already computed the first token. Reuse it for both methods.
        latent.append(np.column_stack([tokens[:n]] + [((x @ w + b) @ readout).argmax(axis=1) for w, b in heads]))
        baseline.append(np.repeat(tokens[:n, None], args.block, axis=1))
    if not reference:
        p.error('No held-out windows of the requested block size')
    ref = np.concatenate(reference)
    print(json.dumps({'block': args.block, 'target_readout_agreement': float(agreement),
                      'repeat_first': score(ref, np.concatenate(baseline)),
                      'latent': score(ref, np.concatenate(latent))}, indent=2))


if __name__ == '__main__':
    main()
