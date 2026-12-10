"""Experimental C60 graph selection for one real Qwen3 MoE layer."""
import argparse
import json
import statistics
import time

import gguf
import numpy as np


def fullerene():
    phi = (1 + np.sqrt(5))/2
    ico = np.array([np.roll([0, a, b*phi], axis) for a in (-1, 1)
                    for b in (-1, 1) for axis in range(3)])
    dist = np.linalg.norm(ico[:, None]-ico[None, :], axis=-1)
    i, j = np.where(np.isclose(dist, 2))
    v = (2*ico[i]+ico[j])/3
    d = np.linalg.norm(v[:, None]-v[None, :], axis=-1)
    adjacency = np.isclose(d, 2/3)
    assert v.shape == (60, 3) and np.all(adjacency.sum(axis=1) == 3)
    # All-pairs graph distance; tie break by vertex index.
    hop = np.where(adjacency, 1, 100)
    np.fill_diagonal(hop, 0)
    for k in range(60):
        hop = np.minimum(hop, hop[:, k:k+1]+hop[k:k+1])
    return np.argsort(hop, axis=1, kind='stable')


def run(path):
    r = gguf.GGUFReader(path)
    assert r.get_field('general.architecture').contents() == 'qwen3moe'
    t = {x.name: x for x in r.tensors}
    def get(part):
        a = t[f'blk.0.ffn_{part}.weight']
        return gguf.dequantize(a.data, a.tensor_type)
    g, u, d, router = map(get, ('gate_exps', 'up_exps', 'down_exps', 'gate_inp'))
    d = np.ascontiguousarray(d.transpose(0, 2, 1))
    experts, width, hidden = g.shape
    assert width == 96
    k = r.get_field('qwen3moe.expert_used_count').contents()
    graph = fullerene()
    # Assign each vertex one or two consecutive neurons; seed using one
    # representative per vertex. The linear control uses identical seeds.
    vertex = np.arange(width)*60//width
    centres = np.searchsorted(vertex, np.arange(60))
    linear = np.argsort(abs(np.arange(60)[:, None]-np.arange(60)), axis=1, kind='stable')
    orders = {name: np.argsort(np.argsort(order, axis=1)[:, vertex], axis=1, kind='stable')
              for name, order in [('fullerene', graph), ('linear', linear)]}
    cg, cu = np.ascontiguousarray(g[:, centres]), np.ascontiguousarray(u[:, centres])
    rng = np.random.default_rng(42)
    def silu(z):
        return z * np.exp(-np.logaddexp(0, -z))
    def fn(x, ids, p, order=None, budget=96):
        y = np.zeros(hidden, dtype=np.float32)
        for e, w in zip(ids, p):
            if order is None:
                gv, uv, dv = g[e], u[e], d[e]
            else:
                seed = np.argmax(abs(silu(cg[e] @ x)*(cu[e] @ x)))
                idx = order[seed, :budget]
                gv, uv, dv = g[e, idx], u[e, idx], d[e, idx]
            y += w*((silu(gv @ x)*(uv @ x)) @ dv)
        return y
    samples = []
    for x in rng.standard_normal((32, hidden), dtype=np.float32):
        s = router @ x
        ids = np.argsort(s)[-k:][::-1]
        p = np.exp(s[ids]-s[ids[0]])
        samples.append((x, ids, p/p.sum()))
    ref = np.stack([fn(*s) for s in samples])
    configs = [('dense', 96, None)] + [(name, n, order) for n in (32, 64, 96)
                                       for name, order in orders.items()]
    times = [[] for _ in configs]
    for _ in range(5):
        for j in rng.permutation(len(configs)):
            _, n, order = configs[j]
            start = time.perf_counter_ns()
            for s in samples:
                fn(*s, order=order, budget=n)
            times[j].append((time.perf_counter_ns()-start)/len(samples)/1e6)
    rows = []
    for (name, n, order), timing in zip(configs, times):
        out = np.stack([fn(*s, order=order, budget=n) for s in samples])
        if n == 96:
            np.testing.assert_allclose(out, ref, rtol=2e-4, atol=2e-4)
        rows.append(dict(layout=name, neurons_per_expert=n, ms_per_input=statistics.median(timing),
                         relative_l2=float(np.linalg.norm(out-ref)/np.linalg.norm(ref)),
                         repeats_ms=timing))
    return dict(layer=0, inputs=len(samples), routed=k, experts=experts, rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    print(json.dumps(run(p.parse_args().model), indent=2))
