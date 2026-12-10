"""Paired CPU generation using the patched llama.cpp simple runner."""
import json
import os
import re
import subprocess
import sys

PROMPTS = [
    'def is_even(n: int) -> bool:\n    return',
    'def factorial(n: int) -> int:\n    """Return n factorial."""\n',
    'The capital of France is',
]

if __name__ == '__main__':
    runner, model, raw = sys.argv[1:]
    results = []
    for prompt in PROMPTS:
        for repeat in range(3):
            pair = {}
            for arm in (('gguf', 'c60') if repeat % 2 == 0 else ('c60', 'gguf')):
                env = os.environ.copy()
                env.pop('C60_RAW_WEIGHTS', None)
                if arm == 'c60':
                    env['C60_RAW_WEIGHTS'] = raw
                p = subprocess.run([runner, '-m', model, '-ngl', '0', '-n', '40', prompt],
                                   env=env, capture_output=True, text=True, check=True)
                ids = [int(t) for t in re.findall(r'^C60_TOKEN (\d+)$', p.stderr, re.M)]
                n, seconds, rate = re.search(r'decoded (\d+) tokens in ([\d.]+) s, speed: ([\d.]+)', p.stderr).groups()
                assert ids and int(n) <= len(ids) <= int(n) + 1
                pair[arm] = dict(text=p.stdout, ids=ids, eog=len(ids) > int(n),
                                 seconds=float(seconds), tokens_per_second=float(rate))
            results.append(dict(prompt=prompt, repeat=repeat, **pair))
    print(json.dumps(results, indent=2))
