"""Matched CPU A/B on an original GGUF and byte-identical tensor copies."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import tempfile

import gguf
import numpy as np

from tools.embed_draft_policy import pack

TRAIN = ('def multiply(a, b):\n    return', 'def concatenate(a, b):\n    return',
         'Complete the repeating list: January February March January February March',
         'A dog sat at the gate and waited for')
TEST = {
    'code': 'def is_even(n: int) -> bool:\n    return',
    'code_new': 'def sum_of_squares(values):\n    return',
    'repeat': 'red green blue red green blue red green blue red green blue',
    'repeat_new': 'alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta',
    'prose': 'The capital of France is',
    'prose_new': 'The door had been left unlocked. When Mara stepped inside,',
}


def run(runner, model, prompt, flags, repeats):
    env = {k: v for k, v in os.environ.items() if k not in (
        'TRIE_MIN_MATCH', 'TRIE_PARSE_SPECIAL', 'LLAMA_TEST_KV_CODEC', 'LLAMA_TEST_GPU_LAYERS')}
    env.update(C60_THREADS='2', TRIE_REPEATS=str(repeats), TRIE_LOG_IDS='1')
    p = subprocess.run([runner, str(model), prompt, '40', '8', '--checkpoint', *flags],
                       capture_output=True, text=True, env=env, timeout=120)
    rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith('{')]
    if not rows or (p.returncode and rows[-1]['parity']) or (not p.returncode and len(rows) != repeats):
        raise RuntimeError(p.stderr[-4000:])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runner')
    parser.add_argument('model', type=Path)
    a = parser.parse_args()
    # Frequency-selected phrase prior, not the historical JEPA-selected MoE book.
    paths = Counter()
    for prompt in TRAIN:
        ids = run(a.runner, a.model, prompt, ['--taala', '0'], 1)[0]['base_ids']
        paths.update(tuple(ids[i:i+7]) for i in range(len(ids)-6))
    book = '\n'.join('4 ' + ' '.join(map(str, p[:4])) + ' 3 ' + ' '.join(map(str, p[4:]))
                     for p, _ in paths.most_common(128))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        variants = {'gated': ('', [7]), 'phrase': (book, [7]),
                    'paced': ('', [3, 2, 2]), 'full': (book, [3, 2, 2])}
        orig = gguf.GGUFReader(a.model)
        for name, (prior, caps) in variants.items():
            file = d / f'{name}.gguf'
            pack(a.model, file, prior, caps, 4)
            copy = gguf.GGUFReader(file)
            if len(orig.tensors) != len(copy.tensors):
                raise RuntimeError('tensor count changed')
            for x, y in zip(orig.tensors, copy.tensors, strict=True):
                if x.name != y.name or x.tensor_type != y.tensor_type or not np.array_equal(x.shape, y.shape) or (
                        not np.array_equal(x.data.view(np.uint8), y.data.view(np.uint8))):
                    raise RuntimeError(f'tensor changed: {x.name}')
        arms = [('trie', a.model, ['--trie']), ('inert', d / 'full.gguf', ['--taala', '0'])]
        arms.extend((name, d / f'{name}.gguf', ['--embedded-policy']) for name in variants)
        arms.extend((name + '_latent', d / f'{name}.gguf',
                     ['--embedded-policy', '--latent-gate', '0.95']) for name in ('gated', 'full'))
        for i, (case, prompt) in enumerate(TEST.items()):
            outputs = {}
            for name, model, flags in arms[::(-1 if i % 2 else 1)]:
                outputs[name] = run(a.runner, model, prompt, flags, 3)
            ref = outputs['trie'][0]
            for name, rows in outputs.items():
                for row in rows:
                    match = (row['base_ids'], row['eos']) == (ref['base_ids'], ref['eos'])
                    print(json.dumps(dict(case=case, arm=name, original_base_match=match, **row)), flush=True)


if __name__ == '__main__':
    main()
