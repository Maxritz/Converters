"""Build byte-matched GGUF expert trials with native ggml Q2_K/Q3_K."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import re

import gguf
import numpy as np

from experiments.plan_quant_budget import plan

EXPERT = re.compile(r'blk\.\d+\.ffn_(gate|up)_exps\.weight')
Q = gguf.GGMLQuantizationType


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out_dir', type=Path)
    p.add_argument('ggml_base', type=Path)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    reader = gguf.GGUFReader(a.source)
    candidates = [t for t in reader.tensors if EXPERT.fullmatch(t.name)]
    if (len(candidates) != 56 or any(t.tensor_type != Q.Q4_K or list(t.shape) != [1024,96,32] for t in candidates)
            or any(k.startswith('split.') for k in reader.fields) or reader.endianess != gguf.GGUFEndian.LITTLE):
        raise ValueError('expected the unsplit little-endian 28-layer Qwen MoE fixture')
    quant = c.CDLL(str(a.ggml_base.resolve())).ggml_quantize_chunk
    quant.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_int64, c.c_int64, c.c_int64, c.c_void_p]
    quant.restype = c.c_size_t
    packed = {}
    options = {}
    for t in candidates:
        original = np.ascontiguousarray(gguf.dequantize(t.data, t.tensor_type), dtype=np.float32)
        group = [dict(format='Q4_K', bytes=t.n_bytes, loss=0.)]
        packed[t.name] = {}
        for kind in (Q.Q2_K, Q.Q3_K):
            block, size = gguf.GGML_QUANT_SIZES[kind]
            output = np.empty((*original.shape[:-1], original.shape[-1]//block*size), dtype=np.uint8)
            width = original.shape[-1]
            if quant(kind, original.ctypes.data, output.ctypes.data, 0, original.size//width, width, None) != output.nbytes:
                raise RuntimeError('native quantization returned wrong byte count')
            error = gguf.dequantize(output, kind)-original
            # Weight-only normalized reconstruction proxy, not language-model loss.
            loss = float(np.sum(error**2, dtype=np.float64)/np.sum(original**2, dtype=np.float64))
            group.append(dict(format=kind.name, bytes=output.nbytes, loss=loss))
            packed[t.name][kind.name] = output
        options[t.name] = group
    fixed = int(a.source.stat().st_size - sum(t.n_bytes for t in candidates))
    names = sorted(options, key=lambda k: (int(k.split('.')[1]), k))
    def cost(assign):
        return fixed + sum(next(o['bytes'] for o in options[k] if o['format']==v) for k,v in assign.items())
    selected = set(np.linspace(0,55,30,dtype=int))
    uniform = {name: 'Q3_K' if i in selected else 'Q4_K' for i,name in enumerate(names)}
    budget = cost(uniform)
    ranked = plan({k: [x for x in v if x['format'] != 'Q2_K'] for k,v in options.items()}, fixed, budget, True)
    mixed = plan(options, fixed, budget, True)
    q2_only = plan({k: [o for o in v if o['format'] != 'Q3_K'] for k,v in options.items()}, fixed, budget, True)
    assignments = {'proxy_q2': q2_only['assignment'], 'spread_q3': uniform, 'proxy_q3': ranked['assignment'], 'proxy_mix': mixed['assignment'],
                   'all_q3': dict.fromkeys(names, 'Q3_K')}
    for arm, assignment in assignments.items():
        path = a.out_dir / f'{arm}.gguf'
        if path.exists():
            raise FileExistsError(path)
        arch = reader.get_field('general.architecture').contents()
        writer = gguf.GGUFWriter(path, arch)
        for key, field in reader.fields.items():
            if key.startswith('GGUF.') or key in ('general.architecture','general.file_type'):
                continue
            if key == 'general.alignment':
                writer.add_custom_alignment(field.contents())
            else:
                writer.add_key_value(key, field.contents(), field.types[0], field.types[-1] if len(field.types)>1 else None)
        for t in reader.tensors:
            kind = Q[assignment.get(t.name, t.tensor_type.name)]
            data = t.data if kind == t.tensor_type else packed[t.name][kind.name]
            writer.add_tensor_info(t.name, data.shape, data.dtype, data.nbytes, kind)
        writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_ti_data_to_file()
        for t in reader.tensors:
            kind = assignment.get(t.name, t.tensor_type.name)
            writer.write_tensor_data(t.data if kind == t.tensor_type.name else packed[t.name][kind])
        writer.close()
        out = gguf.GGUFReader(path)
        for t,u in zip(reader.tensors,out.tensors,strict=True):
            expected = Q[assignment.get(t.name,t.tensor_type.name)]
            if (t.name != u.name or tuple(t.shape) != tuple(u.shape) or u.tensor_type != expected or
                    (t.tensor_type == expected and hashlib.sha256(t.data).digest()!=hashlib.sha256(u.data).digest())):
                raise RuntimeError(f'tensor verification failed: {t.name}')
        print(json.dumps(dict(arm=arm, bytes=path.stat().st_size, assignment=assignment,
                              proxy=sum(next(o['loss'] for o in options[k] if o['format']==v) for k,v in assignment.items()))),flush=True)


if __name__ == '__main__':
    main()
