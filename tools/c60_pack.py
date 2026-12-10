"""Experimental lossless-in-FP32 C60 layout; original GGUF remains authoritative."""
import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np

BLOCK = 32
ALLOWED = {gguf.GGMLQuantizationType[k] for k in ('F16', 'BF16', 'Q8_0')}


def pack(source, output, *, allow_k_quants=False):
    source, output = Path(source), Path(output)
    if output.suffix != '.c60' or output.resolve() == source.resolve():
        raise ValueError('output must be a separate .c60 file')
    reader = gguf.GGUFReader(source)
    if reader.get_field('general.architecture').contents() != 'falcon-h1':
        raise ValueError('expected falcon-h1')
    count = reader.get_field('falcon-h1.block_count').contents()
    width = reader.get_field('falcon-h1.feed_forward_length').contents()
    hidden = reader.get_field('falcon-h1.embedding_length').contents()
    if min(count, width, hidden) <= 0 or width % BLOCK:
        raise ValueError('invalid dimensions or FFN width not divisible by 32')
    tensors = {t.name: t for t in reader.tensors}
    allowed = ALLOWED | ({gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K}
                         if allow_k_quants else set())
    layers = []
    for i in range(count):
        trio = []
        for part, shape in [('gate', (hidden, width)), ('up', (hidden, width)),
                            ('down', (width, hidden))]:
            name = f'blk.{i}.ffn_{part}.weight'
            t = tensors.get(name)
            if t is None or tuple(t.shape) != shape or t.tensor_type not in allowed:
                raise ValueError(f'{name}: missing, wrong shape, or unsupported tensor type')
            if name.replace('.weight', '.bias') in tensors:
                raise ValueError(f'{name}: FFN bias not supported')
            trio.append(t)
        layers.append(trio)
    with source.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    manifest = dict(format='c60-layout-poc-v1', source_sha256=digest,
                    block=BLOCK, layers=count, hidden=hidden, intermediate=width,
                    source_ffn_types=sorted({t.tensor_type.name for trio in layers for t in trio}),
                    center_policy='midpoint_lower_index', order=['gate', 'up', 'down_transposed'])
    rng = np.random.default_rng(42)
    worst = 0.0
    # Exclusive creation avoids overwriting any existing file, including the source.
    with output.open('xb') as f:
        try:
            import zipfile
            with zipfile.ZipFile(f, 'w', allowZip64=True) as z:
                z.writestr('manifest.json', json.dumps(manifest))
                for i, trio in enumerate(layers):
                    gate, up, down = [gguf.dequantize(t.data, t.tensor_type).astype(np.float32) for t in trio]
                    units = np.asarray(np.stack([gate, up, down.T], axis=1).reshape(
                        width // BLOCK, BLOCK, 3, hidden).transpose(0, 2, 1, 3), dtype='<f4', order='C')
                    if not np.isfinite(units).all():
                        raise ValueError(f'layer {i}: nonfinite weights')
                    with z.open(f'layer_{i}.npy', 'w', force_zip64=True) as entry:
                        np.save(entry, units, allow_pickle=False)
                    x = rng.standard_normal((8, hidden), dtype=np.float32)
                    g = x @ gate.T
                    expected = (g * np.exp(-np.logaddexp(0, -g)) * (x @ up.T)) @ down.T
                    g = x @ units[:, 0].transpose(0, 2, 1)
                    actual = ((g * np.exp(-np.logaddexp(0, -g)) *
                               (x @ units[:, 1].transpose(0, 2, 1))) @ units[:, 2]).sum(axis=0)
                    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)
                    worst = max(worst, float(np.max(np.abs(actual - expected))))
        except BaseException:
            output.unlink()
            raise
    return dict(layers=count, units_per_layer=width // BLOCK, max_abs_error=worst, skip_rate=0.0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('output')
    p.add_argument('--allow-k-quants', action='store_true',
                   help='Allow experimental FP32 repacking from Q4_K/Q6_K weights')
    a = p.parse_args()
    print(json.dumps(pack(a.source, a.output, allow_k_quants=a.allow_k_quants), indent=2))
