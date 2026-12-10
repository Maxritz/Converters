"""Compare upstream Kraken-x CPU KV codecs, including the upstream rot4 mode."""
import argparse
import json
import re
import subprocess
from pathlib import Path

PROMPTS = {
    'prose': 'The capital of France is',
    'code': 'def is_even(n: int) -> bool:\n    return',
    'repeat': 'red green blue red green blue red green blue red green blue',
}


def run(runner, model, prompt, codec, ctx, tokens):
    command = [runner,'--model',model,'--prompt',prompt,'--max-tokens',str(tokens),
               '--ctx',str(ctx),'--threads','2','--temp','0','--kv-quant',codec]
    p = subprocess.run(command,capture_output=True,text=True,check=True)
    kv = re.search(r'workspaces ready:.*?KV=(\d+) MiB',p.stderr)
    rate = re.search(r'\[stats\s*\] decode\s+(\d+) tok in .*?= ([\d.]+) tok/s',p.stderr)
    if not kv or not rate:
        raise RuntimeError(f'missing Kraken metrics for {codec}: {p.stderr[-1500:]}')
    return dict(codec=codec,kv_reported_mib=int(kv[1]),tokens=int(rate[1]),decode_tps=float(rate[2]),text=p.stdout)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runner');p.add_argument('model')
    p.add_argument('--ctx',type=int,default=1024)
    p.add_argument('--tokens',type=int,default=24)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--long-prompt',type=Path)
    a=p.parse_args()
    cases=dict(PROMPTS) if a.long_prompt is None else {'long':a.long_prompt.read_text()}
    codecs=['f16','int8','rot4','turbo3']
    for case,prompt in cases.items():
        for rep in range(a.repeats):
            order=codecs[rep%4:]+codecs[:rep%4]
            for codec in order:
                print(json.dumps(dict(case=case,repeat=rep,ctx=a.ctx,**run(a.runner,a.model,prompt,codec,a.ctx,a.tokens))),flush=True)
