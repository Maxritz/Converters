"""Report embedding and output projection storage without rewriting a GGUF."""
import argparse
import json

import gguf


def describe(tensor):
    width = int(tensor.shape[0])
    block, size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
    if width % block:
        raise ValueError(f'{tensor.name}: row width {width} not divisible by {block}')
    stride = width // block * size
    return {
        'name': tensor.name, 'gguf_shape': [int(x) for x in tensor.shape],
        'type': tensor.tensor_type.name, 'block_elements': block,
        'block_bytes': size, 'row_bytes': stride, 'payload_bytes': int(tensor.n_bytes),
        'offset_bytes': int(tensor.data_offset), 'row_stride_multiple_of_64': stride % 64 == 0,
        'tensor_offset_multiple_of_64': int(tensor.data_offset) % 64 == 0,
    }


def audit(path):
    reader = gguf.GGUFReader(path)
    tensors = {t.name: t for t in reader.tensors}
    embedding = tensors.get('token_embd.weight')
    if embedding is None:
        raise ValueError('no standard token_embd.weight tensor')
    head = tensors.get('output.weight')
    return {
        'architecture': reader.get_field('general.architecture').contents(),
        'embedding': describe(embedding),
        'output': describe(head) if head is not None else None,
        'output_storage': 'separate' if head is not None else 'no explicit output.weight; verify tying in model loader',
        'expert_weight_tensors': sum('_exps.weight' in t.name for t in reader.tensors),
        'notes': 'GGUF file offsets are not GPU device addresses. A non-64-byte row stride is not a portability failure.',
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    print(json.dumps(audit(p.parse_args().model), indent=2))
