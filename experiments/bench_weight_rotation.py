"""Compare standard Q4_0 with compensated orthogonal block transforms."""
import argparse
import json
import math
import time

import gguf
import numpy as np


Q4 = gguf.GGMLQuantizationType.Q4_0


def hadamard(x):
    width = x.shape[-1]
    result = x.copy()
    for step in (1, 2, 4, 8, 16):
        pairs = result.reshape(*x.shape[:-1], -1, 2, step)
        a, b = pairs[..., 0, :].copy(), pairs[..., 1, :].copy()
        pairs[..., 0, :], pairs[..., 1, :] = a + b, a - b
    return result / np.float32(math.sqrt(width))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    args = p.parse_args()
    reader = gguf.GGUFReader(args.model)
    rng = np.random.default_rng(42)
    tensors = [t for t in reader.tensors if t.name.endswith(('ffn_up.weight', 'ffn_down.weight', 'ffn_gate.weight'))
               and len(t.shape) == 2 and t.shape[0] % 32 == 0]
    if not tensors:
        raise ValueError('no eligible FFN matrices')
    for t in tensors:
        w = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
        x = rng.standard_normal((24, w.shape[1]), dtype=np.float32)
        sign = rng.choice(np.array([-1, 1], dtype=np.float32), size=w.shape[1])
        ref = x @ w.T
        for mode in ('plain', 'hadamard32', 'signed_hadamard32'):
            def transform(v):
                if mode == 'plain':
                    return v
                if mode == 'signed_hadamard32':
                    v = v*sign
                return hadamard(v.reshape(v.shape[0], -1, 32)).reshape(v.shape)
            wr = transform(w)
            encoded = gguf.quantize(wr, Q4)
            wq = gguf.dequantize(encoded, Q4)
            start = time.perf_counter()
            xr = transform(x)
            elapsed = (time.perf_counter() - start)*1000
            ideal = xr @ wr.T
            out = xr @ wq.T
            print(json.dumps(dict(tensor=t.name, mode=mode, source=t.tensor_type.name,
                                  packed_bytes=encoded.nbytes, activation_transform_ms=elapsed,
                                  orthogonal_error=float(np.linalg.norm(ideal-ref)/np.linalg.norm(ref)),
                                  weight_error=float(np.linalg.norm(wq-wr)/np.linalg.norm(wr)),
                                  matmul_error=float(np.linalg.norm(out-ref)/np.linalg.norm(ref)))), flush=True)


if __name__ == '__main__':
    main()
