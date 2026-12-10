"""Paired stock llama.cpp CPU generation on original and Q4_0 Qwen MoE."""
import json
import os
import re
import subprocess
import sys

PROMPTS = {
    'code': 'def is_even(n: int) -> bool:\n    return',
    'prose': 'The capital of France is',
    'repeat': 'red green blue red green blue red green blue red green blue',
}

if __name__ == '__main__':
    runner, original, q4, *hybrid = sys.argv[1:]
    models = dict(original=original, q4_0=q4)
    if hybrid:
        models[os.environ.get('QWEN_THIRD_LABEL', 'hybrid')] = hybrid[0]
    env = dict(os.environ, C60_THREADS='2')
    for case,prompt in PROMPTS.items():
        for rep in range(3):
            row = dict(case=case,prompt=prompt,repeat=rep)
            arms = list(models)
            order = arms[rep:]+arms[:rep] if len(arms) == 3 else (arms if rep%2==0 else arms[::-1])
            for arm in order:
                p=subprocess.run([runner,'-m',models[arm],'-ngl','0','-n','48',prompt],
                                 env=env,check=True,capture_output=True,text=True)
                ids=[int(t) for t in re.findall(r'^C60_TOKEN (\d+)$',p.stderr,re.M)]
                n,wall,rate=re.search(r'decoded (\d+) tokens in ([\d.]+) s, speed: ([\d.]+)',p.stderr).groups()
                decode=re.search(r'^.*?:\s+eval time =\s+[\d.]+ ms\s+/\s+\d+ runs\s+\(\s+[\d.]+ ms per token,\s+([\d.]+) tokens per second\)',p.stderr,re.M)
                assert ids and decode and int(n)<=len(ids)<=int(n)+1
                row[arm]=dict(ids=ids,text=p.stdout,eog=len(ids)>int(n),wall_s=float(wall),
                              inclusive_tps=float(rate),decode_tps=float(decode[1]))
            print(json.dumps(row),flush=True)
