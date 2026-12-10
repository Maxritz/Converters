"""Quantize routed GGUF expert weights to standard TQ1_0, preserving other tensors."""
import argparse
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import gguf
import numpy as np


EXPERT = re.compile(r'blk\.\d+\.ffn_(?:gate|up|down|gate_up)_exps\.weight')
TARGET = gguf.GGMLQuantizationType.TQ1_0
BLOCK, BYTES = gguf.GGML_QUANT_SIZES[TARGET]
FLOAT_SOURCE = {gguf.GGMLQuantizationType[name] for name in ('F16', 'BF16', 'F32')}


def convert(src: Path, dst: Path, *, allow_requantize=False, target=TARGET, keep_unaligned=False, layers=None):
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    reader = gguf.GGUFReader(src)
    if sys.byteorder != 'little' or reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError('Only little-endian GGUF on little-endian hosts is supported')
    if any(key.startswith(('split.', 'bitnet.', 'vulkan_native.')) for key in reader.fields):
        raise ValueError('Expected an unsplit, standard GGUF, not a custom layout')
    arch = reader.fields['general.architecture'].contents()
    count_field = reader.get_field(f'{arch}.expert_count')
    if count_field is None or count_field.contents() < 2:
        raise ValueError('No routed MoE expert count in GGUF metadata')
    count = count_field.contents()
    if target not in (TARGET, gguf.GGMLQuantizationType.TQ2_0):
        raise ValueError("Unsupported ternary type")
    block, block_bytes = gguf.GGML_QUANT_SIZES[target]
    experts = [t for t in reader.tensors if EXPERT.fullmatch(t.name)
               and (layers is None or int(t.name.split(".")[1]) in layers)]
    if not experts:
        raise ValueError('No recognized routed expert tensors')
    for t in experts:
        if len(t.shape) != 3 or int(t.shape[2]) != count:
            raise ValueError(f'Unsupported expert shape for {t.name}: {t.shape}')
    if keep_unaligned:
        experts = [t for t in experts if int(t.shape[0]) % block == 0]
    if not experts:
        raise ValueError("No row-aligned routed expert tensors")
    for t in experts:
        if int(t.shape[0]) % block:
            raise ValueError(f"Unsupported expert shape for {t.name}: {t.shape}")
        if t.tensor_type not in FLOAT_SOURCE and t.tensor_type != target and not allow_requantize:
            raise ValueError(f'{t.name} is already quantized; pass --allow-requantize to proceed')
    names = {t.name for t in experts}
    with TemporaryDirectory(dir=dst.parent) as work:
        staged = Path(work) / 'staged.gguf'
        writer = gguf.GGUFWriter(staged, arch)
        try:
            for key, field in reader.fields.items():
                if key.startswith('GGUF.') or key in {'general.architecture', 'general.file_type', 'general.quantization_version'}:
                    continue
                if key == 'general.alignment':
                    writer.add_custom_alignment(field.contents())
                    continue
                writer.add_key_value(key, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
            writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
            for t in reader.tensors:
                if t.name in names:
                    shape = tuple(int(d) for d in t.shape[::-1])
                    packed_shape = (*shape[:-1], shape[-1] // block * block_bytes)
                    writer.add_tensor_info(t.name, packed_shape, np.dtype('uint8'), int(t.n_elements) // block * block_bytes, target)
                else:
                    writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.n_bytes, t.tensor_type)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for t in reader.tensors:
                if t.name not in names or t.tensor_type == target:
                    writer.write_tensor_data(t.data)
                    continue
                shape = tuple(int(d) for d in t.shape[::-1])
                packed = np.empty((*shape[:-1], shape[-1] // block * block_bytes), dtype=np.uint8)
                for i in range(shape[0]):
                    for start in range(0, shape[1], 256):
                        rows = slice(start, start + 256)
                        fp = gguf.quants.dequantize(t.data[i, rows], t.tensor_type)
                        if not np.isfinite(fp).all():
                            raise ValueError(f'Nonfinite values in {t.name}')
                        packed[i, rows] = gguf.quants.quantize(fp, target)
                writer.write_tensor_data(packed)
        finally:
            writer.close()
        # Same-filesystem atomic publish, refusing to replace an existing file.
        os.link(staged, dst)
    return len(experts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--allow-requantize', action='store_true')
    parser.add_argument('--format', choices=('tq1_0','tq2_0'), default='tq1_0')
    parser.add_argument('--keep-unaligned', action='store_true', help='Keep experts whose rows do not fit ternary blocks')
    parser.add_argument('--layers', type=int, nargs='+', help='Only convert selected layer indices')
    args = parser.parse_args()
    target = gguf.GGMLQuantizationType[args.format.upper()]
    try:
        count = convert(args.source, args.output, allow_requantize=args.allow_requantize, target=target, keep_unaligned=args.keep_unaligned, layers=args.layers)
    except (ValueError, KeyError, NotImplementedError, OSError) as exc:
        parser.exit(1, f'Conversion failed: {exc}\n')
    print(f'{count} expert tensors in standard {target.name}; {args.source.stat().st_size:,} → {args.output.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
