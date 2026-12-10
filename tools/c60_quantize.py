"""Requantize a C60 FP32 sidecar to ggml Q4_0, preserving unit layout."""
import argparse
import json
from pathlib import Path
import zipfile

import gguf
import numpy as np


def convert(source, output):
    output = Path(output)
    qtype = gguf.GGMLQuantizationType.Q4_0
    worst = 0.0
    with zipfile.ZipFile(source) as src:
        m = json.loads(src.read('manifest.json'))
        if m['format'] != 'c60-layout-poc-v1' or m['block'] != 32 or m['hidden'] % 32:
            raise ValueError('requires FP32 C60 with hidden width divisible by 32')
        shape = (m['intermediate']//32, 3, 32, m['hidden'])
        with output.open('xb') as f:
            try:
                with zipfile.ZipFile(f, 'w', allowZip64=True) as dst:
                    for i in range(m['layers']):
                        name = f'layer_{i}.npy'
                        with src.open(name) as item:
                            a = np.load(item, allow_pickle=False)
                        if a.shape != shape or a.dtype != np.dtype('<f4') or not np.isfinite(a).all():
                            raise ValueError(f'invalid FP32 layer {i}')
                        q = gguf.quantize(a, qtype)
                        reconstructed = gguf.dequantize(q, qtype)
                        if not np.isfinite(reconstructed).all():
                            raise ValueError(f'nonfinite Q4_0 reconstruction at layer {i}')
                        denom = np.linalg.norm(a.ravel())
                        error = np.linalg.norm((a-reconstructed).ravel())
                        worst = max(worst, float(error/denom) if denom else 0.0)
                        with dst.open(name, 'w', force_zip64=True) as item:
                            np.save(item, q, allow_pickle=False)
                    dst.writestr('manifest.json', json.dumps(dict(
                        m, format='c60-layout-q4_0-v1', encoding='Q4_0',
                        logical_layer_shape=shape, stored_layer_shape=(*shape[:-1], m['hidden']//32*18))))
            except BaseException:
                output.unlink()
                raise
    return dict(layers=m['layers'], output_bytes=output.stat().st_size, max_layer_relative_l2=worst)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('output')
    args = p.parse_args()
    print(json.dumps(convert(args.source, args.output), indent=2))
