"""One-layer Qwen MoE: six five-slot pyramids per 30-slot box."""
import argparse
import json
import statistics
import time

import gguf
import numpy as np



def run(path):
    r = gguf.GGUFReader(path)
    if r.get_field('general.architecture').contents() != 'qwen3moe':
        raise ValueError('expected Qwen3 MoE')
    tensors = {t.name: t for t in r.tensors}
    def get(part):
        t = tensors[f'blk.0.ffn_{part}.weight']
        return gguf.dequantize(t.data, t.tensor_type)
    g, u, d, router = map(get, ('gate_exps', 'up_exps', 'down_exps', 'gate_inp'))
    d = np.ascontiguousarray(d.transpose(0, 2, 1))
    e, w, h = g.shape
    assert w == 96
    k = r.get_field('qwen3moe.expert_used_count').contents()
    # Six faces per box, five independent weight slots per face pyramid.
    # Order within each pyramid: apex then four base vertices. Slots are
    # independent even when their geometric vertices coincide.
    linear = np.arange(90).reshape(3, 6, 5)
    remainder = np.arange(90,96)
    gr, ur, dr = [np.ascontiguousarray(a[:, remainder]) for a in (g,u,d)]
    rng = np.random.default_rng(17)
    fit, test = rng.standard_normal((384, h), dtype=np.float32), rng.standard_normal((64, h), dtype=np.float32)
    def silu(x):
        return x*np.exp(-np.logaddexp(0, -x))
    def route(x):
        s = router @ x
        ids = np.argsort(s)[-k:][::-1]
        p = np.exp(s[ids]-s[ids[0]])
        return x, ids, p/p.sum()
    samples = [route(x) for x in test]
    def dense(x, ids, p):
        return sum(w*((silu(g[i] @ x)*(u[i] @ x)) @ d[i]) for i, w in zip(ids, p))
    ref = np.stack([dense(*s) for s in samples])
    # Fit a three-score linear selector on log RMS of each group's contribution.
    ridge = np.linalg.solve(fit @ fit.T + np.eye(len(fit), dtype=np.float32)*10, fit).T
    configs = [('dense', 3, dense)]
    def prepare(index):
        if index.ndim == 2:
            index = np.broadcast_to(index, (e, 3, 30))
        G, U, D = [np.ascontiguousarray(a[np.arange(e)[:, None, None], index]) for a in (g, u, d)]
        W = np.empty((e, 3, h), np.float32)
        for i in range(e):
            activation = silu(fit @ G[i].transpose(0, 2, 1))*(fit @ U[i].transpose(0, 2, 1))
            y = activation @ D[i]
            target = np.log(np.linalg.norm(y, axis=-1).T+1e-6)
            W[i] = (ridge @ (target-target.mean(axis=0))).T
        return G,U,D,W
    def evaluator(data, n, margin=None, centers=None):
        G,U,D,W = data
        def run_one(x, ids, p, counts=None):
            result = np.zeros(h, dtype=np.float32)
            for i, w in zip(ids,p):
                result += w*((silu(gr[i] @ x)*(ur[i] @ x)) @ dr[i])
                if n == 3:
                    groups = np.arange(3)
                else:
                    if centers is None:
                        scores = W[i] @ x
                    else:
                        gate, up = centers
                        scores = np.abs(silu(gate[i] @ x)*(up[i] @ x))
                    ranked = np.argsort(scores)
                    if margin is None:
                        groups = ranked[-n:]
                    else:
                        groups = ranked[scores[ranked] >= scores[ranked[-1]] - margin]
                if counts is not None:
                    counts.append(6 + 30 * len(groups))
                for j in groups:
                    result += w*((silu(G[i,j] @ x)*(U[i,j] @ x)) @ D[i,j])
            return result
        return run_one
    data = prepare(linear.reshape(3, 30))
    for n in (1,2,3):
        configs.append(('box30', n, evaluator(data, n)))
    for margin in (0.25, 0.5, 1.0):
        configs.append((f'box30_margin_{margin}', 0, evaluator(data, 1, margin)))
    # A shared centre per box, separate from the weights used for computation.
    # Average the six apex projections into one gate/up routing prototype.
    apex = linear[:, :, 0]
    centers = tuple(np.ascontiguousarray(a[:, apex].mean(axis=2)) for a in (g, u))
    for n in (1, 2):
        configs.append(('box30_center', n, evaluator(data, n, centers=centers)))
    timing = [[] for _ in configs]
    for _ in range(5):
        for j in rng.permutation(len(configs)):
            start = time.perf_counter_ns()
            for s in samples:
                configs[j][2](*s)
            timing[j].append((time.perf_counter_ns()-start)/len(samples)/1e6)
    rows=[]
    for j,(label,n,fn) in enumerate(configs):
        counts = []
        out = np.stack([fn(*s) if n else fn(*s, counts=counts) for s in samples])
        if n == 3:
            np.testing.assert_allclose(ref,out,rtol=2e-4,atol=2e-4)
        rows.append(dict(layout=label, mean_neurons=6+n*30 if n else statistics.mean(counts), median_ms=statistics.median(timing[j]),
                         relative_l2=float(np.linalg.norm(out-ref)/np.linalg.norm(ref)), repeats_ms=timing[j]))
    return dict(layer=0, routed_experts=k, fit=len(fit), test=len(test), boxes=3, pyramids_per_box=6, slots_per_pyramid=5, always_on=6, rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    print(json.dumps(run(p.parse_args().model), indent=2))
