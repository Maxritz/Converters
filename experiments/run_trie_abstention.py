"""Calibrate a small confidence gate, then run it on a disjoint CPU suite."""
import argparse
import json
import os
import subprocess

FIT = {
    'code': 'def clamp(x, low, high):\n    return',
    'repeat': 'north south east west north south east west north south east west',
    'prose': 'A small ferry crossed the lake at dawn. On the far shore',
}
TEST = {
    'code': 'def is_even(n: int) -> bool:\n    return',
    'code_new': 'def sum_of_squares(values):\n    return',
    'repeat': 'red green blue red green blue red green blue red green blue',
    'repeat_new': 'alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta',
    'prose': 'The capital of France is',
    'prose_new': 'The door had been left unlocked. When Mara stepped inside,',
    'stop': '<|im_start|>user\nReply with one word: yes.<|im_end|>\n<|im_start|>assistant\n',
    'stop_new': '<|im_start|>user\nWhat is 2 + 2? Give only the number.<|im_end|>\n<|im_start|>assistant\n',
}


def run(a, split, case, prompt, width, reps):
    env = dict(os.environ, C60_THREADS='2', TRIE_MIN_MATCH=str(width), TRIE_REPEATS=str(reps))
    for key in ('TRIE_PARSE_SPECIAL', 'LLAMA_TEST_KV_CODEC'):
        env.pop(key, None)
    if case.startswith('stop'):
        env['TRIE_PARSE_SPECIAL'] = '1'
    p = subprocess.run([a.runner,a.model,prompt,'32','8','--trie'],env=env,capture_output=True,text=True)
    rows = [json.loads(x) for x in p.stdout.splitlines() if x.startswith('{')]
    if (p.returncode and (not rows or rows[-1]['parity'])) or (not p.returncode and len(rows) != reps):
        raise RuntimeError(p.stderr[-1500:])
    for row in rows:
        print(json.dumps(dict(split=split,case=case,prompt=prompt,min_match=width,**row)),flush=True)
    return rows


def total(rows, arm):
    return sum(r[f'{arm}_ms']+r[f'{arm}_prefill_ms'] for r in rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runner'); p.add_argument('model')
    a=p.parse_args()
    contenders=[]
    for w in (2,3,4):
        rows=[r for case,prompt in FIT.items() for r in run(a,'fit',case,prompt,w,1)]
        if all(r['parity'] for r in rows) and any(r['accepted'] for r in rows):
            contenders.append((total(rows,'base')/total(rows,'spec'),w))
    if not contenders:
        raise RuntimeError('no calibration candidate retained parity and accepted any draft')
    score,w=max(contenders)
    print(json.dumps(dict(split='selection',min_match=w,fit_speedup=score)),flush=True)
    for i,(case,prompt) in enumerate(TEST.items()):
        for arm in ((0,w) if i%2==0 else (w,0)):
            run(a,'test',case,prompt,arm,2)
