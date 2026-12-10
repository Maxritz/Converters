"""Test no-second-model suffix or trie drafting with the C60 CPU graph."""
import json
import os
import subprocess
import sys

CASES = {
    'code': 'def is_even(n: int) -> bool:\n    return',
    'repeat': 'red green blue red green blue red green blue red green blue',
    'prose': 'The capital of France is',
}

if __name__ == '__main__':
    runner, model, raw = sys.argv[1:]
    for name, prompt in CASES.items():
        for mode, flags in [('suffix', []), ('trie', ['--trie'])]:
            p = subprocess.run([runner, model, prompt, '40', '8', '--checkpoint', *flags],
                               env=dict(os.environ, C60_RAW_WEIGHTS=raw),
                               capture_output=True, text=True, check=True)
            rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith('{')]
            if len(rows) != 3:
                raise RuntimeError(f'{name}/{mode}: expected three paired measurements')
            for row in rows:
                print(json.dumps(dict(case=name, mode=mode, **row)), flush=True)
