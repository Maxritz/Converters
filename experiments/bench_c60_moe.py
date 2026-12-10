"""Compare contiguous C60 blocks against dense FP32 for the same routed experts."""
import argparse
import json
import statistics
import time

import gguf
import numpy as np


def run(path):
    r = gguf.GGUFReader(path)
    tensors = {t.name: t for t in r.tensors}
    arch = r.get_field('general.architecture').contents()
    if arch != 'qwen3moe':
        raise ValueError('this benchmark expects Qwen3 MoE router semantics')
    k = r.get_field(f'{arch}.expert_used_count').contents()

    def get(name):
        t = tensors[f'blk.0.ffn_{name}.weight']
        return gguf.dequantize(t.data, t.tensor_type)

    g, u, d, router = map(get, ('gate_exps', 'up_exps', 'down_exps', 'gate_inp'))
    experts, width, hidden = g.shape
    blocks = np.ascontiguousarray(np.stack((g, u, d.transpose(0, 2, 1)), axis=2)
                                  .reshape(experts, width//32, 32, 3, hidden)
                                  .transpose(0, 1, 3, 2, 4))
    rng = np.random.default_rng(42)
    inputs = rng.standard_normal((32, hidden), dtype=np.float32)

    def activate(x):
        return x * np.exp(-np.logaddexp(0, -x))

    def dense(x, ids, p):
        return sum(p[j]*((activate(g[i] @ x)*(u[i] @ x)) @ d[i].T)
                   for j, i in enumerate(ids))

    def packed(x, ids, p):
        y = np.zeros(hidden, dtype=np.float32)
        for j, i in enumerate(ids):
            w = blocks[i]
            y += p[j]*((activate(w[:, 0] @ x)*(w[:, 1] @ x))[:, None, :] @ w[:, 2]).sum(axis=0)[0]
        return y

    def route(x):
        scores = router @ x
        ids = np.argsort(scores)[-k:][::-1]
        p = np.exp(scores[ids]-scores[ids[0]])
        return x, ids, p/p.sum()

    samples = [route(x) for x in inputs]
    error = 0.0
    for args in samples:
        a, b = dense(*args), packed(*args)
        np.testing.assert_allclose(a, b, atol=2e-4, rtol=2e-4)
        error = max(error, float(np.linalg.norm(a-b)/np.linalg.norm(a)))
    timings = [[], []]
    for repeat in range(7):
        for i in ([0, 1] if repeat % 2 == 0 else [1, 0]):
            fn = (dense, packed)[i]
            start = time.perf_counter_ns()
            for args in samples:
                fn(*args)
            timings[i].append((time.perf_counter_ns()-start)/len(samples)/1e6)
    return dict(architecture=arch, layer=0, experts=experts, routed=k, units_per_expert=width//32,
                inputs=len(samples), dense_ms=statistics.median(timings[0]),
                packed_ms=statistics.median(timings[1]), max_relative_l2=error,
                dense_repeats_ms=timings[0], packed_repeats_ms=timings[1])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    print(json.dumps(run(p.parse_args().model), indent=2))
