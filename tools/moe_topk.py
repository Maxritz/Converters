"""Make a stock Llama GGUF routing ablation by changing active experts only."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import gguf


def clone_with_topk(source, output, topk):
    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    r = gguf.GGUFReader(source)
    if sys.byteorder != 'little' or r.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError('Expected little-endian GGUF on a little-endian host')
    if r.fields['general.architecture'].contents() != 'llama' or any(
        k.startswith(('split.', 'bitnet.', 'vulkan_native.')) for k in r.fields
    ):
        raise ValueError('Expected a standard, unsplit Llama GGUF')
    count = r.fields['llama.expert_count'].contents()
    prev = r.fields['llama.expert_used_count'].contents()
    if not 1 <= topk <= count or topk == prev:
        raise ValueError(f'Choose a different top-k between 1 and {count} (current {prev})')
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / 'model.gguf'
        w = gguf.GGUFWriter(staged, 'llama')
        try:
            for key, field in r.fields.items():
                if key.startswith('GGUF.') or key == 'general.architecture':
                    continue
                if key == 'general.alignment':
                    w.add_custom_alignment(field.contents())
                else:
                    value = topk if key == 'llama.expert_used_count' else field.contents()
                    w.add_key_value(key, value, field.types[0], field.types[1] if len(field.types) > 1 else None)
            for t in r.tensors:
                w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
        finally:
            w.close()
        os.link(staged, output)
    return prev


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('output')
    p.add_argument('--topk', required=True, type=int)
    args = p.parse_args()
    try:
        prev = clone_with_topk(args.source, args.output, args.topk)
    except (OSError, KeyError, ValueError) as exc:
        p.exit(1, f'{exc}\n')
    print(f'Active experts: {prev} → {args.topk}; tensor bytes unchanged')


if __name__ == '__main__':
    main()
