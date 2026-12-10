"""Equal-budget 3/4/6-slot routing on one real Qwen3 MoE layer."""
import argparse
import json
import statistics
import time

import gguf
import numpy as np


def silu(x):
    return x*np.exp(-np.logaddexp(0, -x))


def groups_for(activation, size):
    # Deterministic disjoint groups: choose the most energetic remaining
    # neuron and its closest remaining co-activating neighbors.
    energy = np.linalg.norm(activation, axis=0)
    unit = activation / np.maximum(energy, 1e-8)
    sim = unit.T @ unit
    remaining = np.ones(activation.shape[1], dtype=bool)
    groups = []
    while remaining.any():
        i = int(np.argmax(np.where(remaining, energy, -np.inf)))
        remaining[i] = False
        rest = np.flatnonzero(remaining)
        neighbors = rest[np.argsort(-sim[i, rest], kind='stable')[:size-1]]
        remaining[neighbors] = False
        groups.append([i, *neighbors])
    return np.array(groups)


def oloid_groups():
    # The oloid is the convex hull of two perpendicular unit circles;
    # each circle's centre lies on the other circle. Sample their rims.
    t = (np.arange(48)+0.5)*2*np.pi/48
    c, q, z = np.cos(t), np.sin(t), np.zeros_like(t)
    points = np.concatenate((np.stack((c,q,z), axis=1),
                             np.stack((1+c,z,q), axis=1)))
    distance = np.sum((points[:,None]-points[None,:])**2, axis=-1)
    remaining = np.ones(96, dtype=bool)
    groups = []
    while remaining.any():
        seed = np.flatnonzero(remaining)[0]
        neighbors = np.argsort(np.where(remaining,distance[seed],np.inf),kind='stable')[:6]
        remaining[neighbors] = False
        groups.append(neighbors)
    index = np.array(groups)
    assert np.array_equal(np.sort(index.ravel()), np.arange(96))
    return index


def run(path, oloid_only=False):
    r = gguf.GGUFReader(path)
    if r.get_field('general.architecture').contents() != 'qwen3moe':
        raise ValueError('expected Qwen3 MoE')
    tensors = {t.name: t for t in r.tensors}
    def get(part):
        t = tensors[f'blk.0.ffn_{part}.weight']
        return gguf.dequantize(t.data, t.tensor_type)
    g, u, d, router = map(get, ('gate_exps', 'up_exps', 'down_exps', 'gate_inp'))
    d = np.ascontiguousarray(d.transpose(0, 2, 1))
    e, width, hidden = g.shape
    assert width == 96
    k = r.get_field('qwen3moe.expert_used_count').contents()
    rng = np.random.default_rng(17)
    fit = rng.standard_normal((384, hidden), dtype=np.float32)
    test = rng.standard_normal((64, hidden), dtype=np.float32)
    activations = silu(fit @ g.transpose(0, 2, 1))*(fit @ u.transpose(0, 2, 1))
    ridge = np.linalg.solve(fit @ fit.T + np.eye(len(fit), dtype=np.float32)*10, fit).T
    samples = []
    for x in test:
        s = router @ x
        ids = np.argsort(s)[-k:][::-1]
        p = np.exp(s[ids]-s[ids[0]])
        samples.append((x, ids, p/p.sum()))

    def dense(x, ids, p):
        return sum(w*((silu(g[i] @ x)*(u[i] @ x)) @ d[i]) for i,w in zip(ids,p))

    ref = np.stack([dense(*s) for s in samples])
    configs = [('dense', 'native_order', width, dense)]

    def evaluator(index, weights, count, coarse):
        G, U, D = [np.ascontiguousarray(a[np.arange(e)[:, None, None], index]) for a in (g,u,d)]
        region_size = index.shape[1]//4
        regions = np.ascontiguousarray(weights.reshape(e,4,region_size,hidden).mean(axis=2))
        def fn(x, ids, p):
            result = np.zeros(hidden, dtype=np.float32)
            for i,w in zip(ids,p):
                if count == index.shape[1]:
                    groups = range(count)
                elif coarse:
                    nregions = min(4, max(2, (count+region_size-1)//region_size))
                    best = np.argsort(regions[i] @ x)[-nregions:]
                    candidates = (best[:, None]*region_size+np.arange(region_size)).ravel()
                    scores = weights[i, candidates] @ x
                    groups = candidates[np.argsort(scores)[-count:]]
                else:
                    groups = np.argsort(weights[i] @ x)[-count:]
                for j in groups:
                    result += w*((silu(G[i,j] @ x)*(U[i,j] @ x)) @ D[i,j])
            return result
        return fn

    shapes = [('hexagon',6), ('oloid',6)] if oloid_only else [('triangle',3), ('rhombus',4), ('hexagon',6), ('oloid',6)]
    for shape, size in shapes:
        for layout in (('rim_neighbors',) if shape == 'oloid' else ('consecutive', 'coactivation')):
            index = (np.array([groups_for(a,size) for a in activations]) if layout == 'coactivation'
                     else np.broadcast_to(np.arange(width).reshape(-1,size),(e,width//size,size)))
            if shape == 'oloid':
                index = np.broadcast_to(oloid_groups(), (e,width//size,size))
            W = np.empty((e,width//size,hidden), dtype=np.float32)
            for i in range(e):
                y = activations[i][:,index[i]].transpose(1,0,2) @ d[i,index[i]]
                target = np.log(np.linalg.norm(y,axis=-1).T+1e-6)
                W[i] = (ridge @ (target-target.mean(axis=0))).T
            full = evaluator(index,W,width//size,False)
            np.testing.assert_allclose(np.stack([full(*s) for s in samples]), ref, rtol=2e-4, atol=2e-4)
            for budget in (12,24,36,48):
                configs.append((shape,layout,budget,evaluator(index,W,budget//size,False)))
                if layout == 'coactivation' and budget in (24,36):
                    configs.append((shape,'coarse',budget,evaluator(index,W,budget//size,True)))
    rows = []
    times = [[] for _ in configs]
    for _ in range(3):
        for i in rng.permutation(len(configs)):
            start = time.perf_counter_ns()
            for s in samples:
                configs[i][3](*s)
            times[i].append((time.perf_counter_ns()-start)/len(samples)/1e6)
    for (shape,layout,budget,fn), timing in zip(configs,times):
        out = np.stack([fn(*s) for s in samples])
        rows.append(dict(shape=shape, layout=layout, neurons=budget, median_ms=statistics.median(timing),
                         relative_l2=float(np.linalg.norm(out-ref)/np.linalg.norm(ref)), repeats_ms=timing))
    return dict(layer=0, routed_experts=k, fit=len(fit), test=len(test), rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('--oloid-only', action='store_true', help='compare oloid against six-slot controls')
    args = p.parse_args()
    print(json.dumps(run(args.model, args.oloid_only), indent=2))
