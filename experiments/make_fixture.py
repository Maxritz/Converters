"""Create a deterministic, untrained Llama GGUF for kernel smoke benchmarks."""
import argparse

import gguf
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    parser.add_argument('--moe', choices=['f16', 'tq1'], help='Four experts, two active; optionally encode only experts as stock TQ1_0')
    parser.add_argument('--q4-experts-from', help='Use expert blocks from this stock-quantized copy of the F16 fixture')
    parser.add_argument('--compact', action='store_true', help='Small ASCII-tokenizer fixture for router tracing')
    parser.add_argument('--ascii-tokenizer', action='store_true', help='Support ASCII trace prompts at full fixture size')
    args = parser.parse_args()
    q4 = {}
    if args.q4_experts_from:
        if args.moe != 'f16':
            parser.error('--q4-experts-from requires --moe f16')
        q4 = {t.name: t for t in gguf.GGUFReader(args.q4_experts_from).tensors}

    rng = np.random.default_rng(42)
    dim, ff, layers, vocab = 1024, 3072, 8, 4096
    if args.compact:
        dim, ff, layers, vocab = 256, 512, 4, 128
    w = gguf.GGUFWriter(args.output, 'llama')
    w.add_name('synthetic-llama')
    if args.moe:
        w.add_expert_count(4)
        w.add_expert_used_count(2)
    w.add_context_length(2048)
    w.add_embedding_length(dim)
    w.add_feed_forward_length(ff)
    w.add_block_count(layers)
    w.add_head_count(16)
    w.add_head_count_kv(4)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_tokenizer_model('llama')
    tokens = (['▁'] + [chr(i) for i in range(33, 127)] if args.compact or args.ascii_tokenizer else [])
    tokens += [f'<unused{i}>' for i in range(vocab - 3 - len(tokens))]
    if not (args.compact or args.ascii_tokenizer):
        tokens = [f'tok{i}' for i in range(3, vocab)]
    w.add_token_list(['<unk>', '<s>', '</s>'] + tokens)
    w.add_token_scores([0.0] * vocab)
    w.add_token_types([2, 3, 3] + [1] * (vocab - 3))
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    def matrix(name, rows, cols):
        w.add_tensor(name, (rng.standard_normal((rows, cols), dtype=np.float32) * 0.02).astype(np.float16))

    def norm(name):
        w.add_tensor(name, np.ones(dim, dtype=np.float32))

    matrix('token_embd.weight', vocab, dim)
    matrix('output.weight', vocab, dim)
    norm('output_norm.weight')
    for i in range(layers):
        p = f'blk.{i}.'
        for name, rows, cols in [('attn_q', dim, dim), ('attn_k', dim // 4, dim),
                                 ('attn_v', dim // 4, dim), ('attn_output', dim, dim),
                                 ('ffn_gate', ff, dim), ('ffn_up', ff, dim), ('ffn_down', dim, ff)]:
            if args.moe and name.startswith('ffn_'):
                a = (rng.standard_normal((4, rows, cols), dtype=np.float32) * 0.02).astype(np.float16)
                name = p + name + '_exps.weight'
                if q4:
                    t = q4[name]
                    if t.tensor_type != gguf.GGMLQuantizationType.Q4_K or tuple(t.shape[::-1]) != a.shape:
                        raise ValueError(f'Expected a matching Q4_K expert tensor: {name}')
                    w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
                elif args.moe == 'tq1':
                    qt = gguf.GGMLQuantizationType.TQ1_0
                    w.add_tensor(name, gguf.quants.quantize(a.astype(np.float32), qt), raw_dtype=qt)
                else:
                    w.add_tensor(name, a)
            else:
                matrix(p + name + '.weight', rows, cols)
        if args.moe:
            matrix(p + 'ffn_gate_inp.weight', 4, dim)
        norm(p + 'attn_norm.weight')
        norm(p + 'ffn_norm.weight')
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == '__main__':
    main()
