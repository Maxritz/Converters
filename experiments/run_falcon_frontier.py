"""Fresh Falcon CPU draft-size, adaptive-cap, and snapshot A/B."""
import argparse
import json
import os
import subprocess

CASES = {
    'code': 'def sum_of_squares(values):\n    return',
    'repeat': 'red green blue red green blue red green blue red green blue',
    'prose': 'The door had been left unlocked. When Mara stepped inside,',
}
ARMS = [('fixed4', 4, {}), ('fixed8', 8, {}), ('fixed16', 16, {}),
        ('fixed32', 32, {}), ('adaptive16', 16, {'TRIE_ADAPTIVE': '1'}),
        ('device16', 16, {'TRIE_DEVICE_CHECKPOINT': '1'}),
        ('partial32', 32, {'TRIE_PARTIAL_INDEX': '1'}),
        ('breaker1', 32, {'TRIE_PARTIAL_INDEX': '1', 'TRIE_BREAKER': '1'}),
        ('breaker2', 32, {'TRIE_PARTIAL_INDEX': '1', 'TRIE_BREAKER': '2'}),
        ('probe_breaker', 32, {'TRIE_PARTIAL_INDEX': '1', 'TRIE_BREAKER': '1', 'TRIE_ADAPTIVE': '1'}),
        ('suffix32', 32, {'TRIE_PROPOSER': 'suffix', 'TRIE_BREAKER': '1'}),
        ('period32', 32, {'TRIE_PROPOSER': 'period', 'TRIE_BREAKER': '1'}),
        ('markov32', 32, {'TRIE_PROPOSER': 'markov', 'TRIE_BREAKER': '1'}),
        ('consensus32', 32, {'TRIE_PROPOSER': 'consensus', 'TRIE_PARTIAL_INDEX': '1', 'TRIE_BREAKER': '1'})]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runner')
    p.add_argument('model')
    p.add_argument('--arms', nargs='+', choices=[name for name, _, _ in ARMS])
    p.add_argument('--holdout', action='store_true')
    a = p.parse_args()
    arms = [arm for arm in ARMS if not a.arms or arm[0] in a.arms]
    env = {k: v for k, v in os.environ.items() if not k.startswith(('TRIE_', 'LLAMA_TEST_'))}
    env.update(TRIE_REPEATS='3', C60_THREADS='2', TRIE_LOG_IDS='1')
    cases = CASES if not a.holdout else {
        'code_heldout': 'def flatten(items):\n    result = []\n    for item in items:',
        'repeat_heldout': 'north south east west north south east west north south east west',
        'prose_heldout': 'The train finally arrived just before dawn. Everyone on the platform',
        'mixed_heldout': 'Explain the following sequence: A B A B A B A B. The reason is',
    }
    for i, (case, prompt) in enumerate(cases.items()):
        reference = None
        for name, block, extra in arms[::(-1 if i % 2 else 1)]:
            run = subprocess.run([a.runner, a.model, prompt, '64', str(block), '--trie', '--checkpoint'],
                                 env=env | extra, text=True, capture_output=True, timeout=60)
            rows = [json.loads(line) for line in run.stdout.splitlines() if line.startswith('{')]
            if name == 'device16' and not rows and 'sequence checkpoint failed' in run.stderr:
                print(json.dumps(dict(case=case, arm=name, block=block, error='device checkpoint save failed')), flush=True)
                continue
            if not rows or (run.returncode and rows[-1]['parity']) or (not run.returncode and len(rows) != 3):
                raise RuntimeError(run.stderr[-2500:])
            if reference is None:
                reference = rows[0]['base_ids'], rows[0]['eos']
            for row in rows:
                match = (row['base_ids'], row['eos']) == reference
                print(json.dumps(dict(case=case, arm=name, block=block, reference_match=match, **row)), flush=True)


if __name__ == '__main__':
    main()
