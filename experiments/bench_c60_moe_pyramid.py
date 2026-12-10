"""One-layer Qwen MoE: three coarse caps on a C60 graph vs linear groups."""
import argparse
import json
import statistics
import time

import gguf
import numpy as np

from experiments.bench_c60_moe_fullerene import fullerene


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
    order = fullerene()
    ranks = np.argsort(order, axis=1)
    seeds = [0, int(order[0, -1])]
    seeds.append(int(np.argmax(ranks[seeds].min(axis=0))))
    vertex = np.arange(w)*60//w
    # Balanced caps: with 96 neurons, assign 32 to each of the three roots.
    ranks = ranks[seeds][:, vertex]
    remaining = set(range(w))
    groups = [[] for _ in seeds]
    for _ in range(32):
        for j in range(3):
            n = min(remaining, key=lambda n: (ranks[j, n], n))
            groups[j].append(n)
            remaining.remove(n)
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
            index = np.broadcast_to(index, (e, 3, 32))
        G, U, D = [np.ascontiguousarray(a[np.arange(e)[:, None, None], index]) for a in (g, u, d)]
        W = np.empty((e, 3, h), np.float32)
        for i in range(e):
            activation = silu(fit @ G[i].transpose(0, 2, 1))*(fit @ U[i].transpose(0, 2, 1))
            y = activation @ D[i]
            target = np.log(np.linalg.norm(y, axis=-1).T+1e-6)
            W[i] = (ridge @ (target-target.mean(axis=0))).T
        return G,U,D,W
    def evaluator(data, n, margin=None):
        G,U,D,W = data
        def run_one(x, ids, p, counts=None):
            result = np.zeros(h, dtype=np.float32)
            for i, w in zip(ids,p):
                if n == 3:
                    groups = np.arange(3)
                else:
                    scores = W[i] @ x
                    ranked = np.argsort(scores)
                    if margin is None:
                        groups = ranked[-n:]
                    else:
                        groups = ranked[scores[ranked] >= scores[ranked[-1]] - margin]
                if counts is not None:
                    counts.append(32 * len(groups))
                for j in groups:
                    result += w*((silu(G[i,j] @ x)*(U[i,j] @ x)) @ D[i,j])
            return result
        return run_one
    # Balanced greedy clustering by cosine of neuron activation profiles.
    coactive = np.empty((e, 3, 32), dtype=np.int64)
    for i in range(e):
        a = (silu(fit @ g[i].T)*(fit @ u[i].T)).T
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
        sim = a @ a.T
        roots = [int(np.argmax(sim.mean(axis=1)))]
        for _ in range(2):
            distance = 1 - sim[roots].max(axis=0)
            distance[roots] = -np.inf
            roots.append(int(np.argmax(distance)))
        remaining = np.ones(w, dtype=bool)
        coactive[i, :, 0] = roots
        remaining[roots] = False
        for j in range(1, 32):
            for c, root in enumerate(roots):
                idx = int(np.argmax(np.where(remaining, sim[root], -np.inf)))
                coactive[i, c, j] = idx
                remaining[idx] = False
    for label, index in [('pyramid', np.array(groups)), ('linear', np.arange(96).reshape(3,32)), ('coactivation', coactive)]:
        data = prepare(index)
        for n in (1,2,3):
            configs.append((label,n,evaluator(data,n)))
        if label == 'coactivation':
            for margin in (0.25, 0.5, 1.0):
                configs.append((f'{label}_margin_{margin}', 0, evaluator(data, 1, margin)))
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
        rows.append(dict(layout=label, mean_neurons=n*32 if n else statistics.mean(counts), median_ms=statistics.median(timing[j]),
                         relative_l2=float(np.linalg.norm(out-ref)/np.linalg.norm(ref)), repeats_ms=timing[j]))
    return dict(layer=0, routed_experts=k, fit=len(fit), test=len(test), roots=seeds, rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    print(json.dumps(run(p.parse_args().model), indent=2))
