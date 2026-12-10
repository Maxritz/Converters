"""Check the archived BitNet packing against stock GGUF decoding, without torch."""
import argparse
import ast
import runpy
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', nargs='?', default='bitnet.zip')
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive, TemporaryDirectory() as scratch:
        pack_path = Path(scratch) / 'pack.py'
        pack_path.write_bytes(archive.read('gguf_bitnet/pack.py'))
        pack = runpy.run_path(str(pack_path))
        source = ast.parse(archive.read('gguf_bitnet/convert.py'))
        functions = {'_quantize_tq1', '_is_gating_logits_tensor'}
        scope = {}
        exec(compile(ast.Module(body=[node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in functions], type_ignores=[]), args.archive, 'exec'), scope)

    experts = np.resize(np.array([-1, 0, 1], dtype=np.int8), (2, 3, 256))
    packed, n = pack['pack_ternary_to_tq2_block_shape'](experts)
    custom = pack['unpack_tq2_bytes_to_ternary'](packed, n).reshape(experts.shape)
    stock = gguf.quants.dequantize(packed, gguf.GGMLQuantizationType.TQ2_0).reshape(experts.shape)
    print('Custom TQ2 round trip:', np.array_equal(custom, experts))
    print('Stock TQ2 matching weights:', np.count_nonzero(stock == experts), '/', n)
    print('Stock TQ2 nonzero weights:', np.count_nonzero(stock))
    tq1, raw_shape, _ = scope['_quantize_tq1'](experts)
    decoded = gguf.quants.dequantize(tq1, gguf.GGMLQuantizationType.TQ1_0)
    print('Archived TQ1 stock shape:', decoded.shape, 'expected:', experts.shape, 'raw:', raw_shape)
    print('TQ1 exact ternary values after manual reshape:', np.array_equal(decoded.reshape(experts.shape), experts))
    for name in ('blk.0.ffn_gate_inp.weight', 'blk.0.ffn_up_exps.weight'):
        print('Router recognized:', name, scope['_is_gating_logits_tensor'](name))
    for t in ('Q4_K', 'TQ1_0', 'TQ2_0'):
        block, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[t]]
        print(t, 'bits/weight:', 8 * size / block)


if __name__ == '__main__':
    main()
