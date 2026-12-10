"""Compare loaded FP32 C60 and dense FFNs, without model or disk timing."""
import argparse
import hashlib
import json
import statistics
import time
import zipfile

import gguf
import numpy as np


def silu(x):
    return x * np.exp(-np.logaddexp(0, -x))


def run(source, sidecar):
    reader = gguf.GGUFReader(source)
    tensors = {t.name: t for t in reader.tensors}
    rng = np.random.default_rng(52)
    rows = []
    with zipfile.ZipFile(sidecar) as z, open(source, 'rb') as f:
        m = json.loads(z.read('manifest.json'))
        if hashlib.file_digest(f, 'sha256').hexdigest() != m['source_sha256']:
            raise ValueError('sidecar does not match source')
        for i in range(m['layers']):
            with z.open(f'layer_{i}.npy') as f:
                blocks = np.load(f, allow_pickle=False)
            g, u, d = [gguf.dequantize(t.data, t.tensor_type) for t in
                       [tensors[f'blk.{i}.ffn_{p}.weight'] for p in ('gate','up','down')]]
            for batch in (1, 32):
                x = rng.standard_normal((batch, m['hidden']), dtype=np.float32)

                def dense():
                    return (silu(x @ g.T) * (x @ u.T)) @ d.T

                def packed():
                    return ((silu(x @ blocks[:, 0].transpose(0, 2, 1)) *
                             (x @ blocks[:, 1].transpose(0, 2, 1))) @ blocks[:, 2]).sum(axis=0)

                a, b = dense(), packed()
                timings = [[], []]
                for rep in range(7):
                    for j in (range(2) if rep % 2 == 0 else (1, 0)):
                        fn = (dense, packed)[j]
                        start = time.perf_counter_ns()
                        for _ in range(20):
                            fn()
                        timings[j].append((time.perf_counter_ns() - start) / 20_000)
                rows.append(dict(layer=i, batch=batch, dense_us=statistics.median(timings[0]),
                                 packed_us=statistics.median(timings[1]),
                                 max_abs_error=float(np.max(np.abs(a-b))),
                                 relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(a))))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('sidecar')
    a = p.parse_args()
    print(json.dumps(run(a.source, a.sidecar), indent=2))
