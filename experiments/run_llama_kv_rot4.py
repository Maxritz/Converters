"""Compare patched llama.cpp Rot4 KV against on-engine FP16/Q8 controls."""
import argparse
import json
import os
import re
import subprocess

from experiments.run_qwen_int4 import PROMPTS


def run(runner, model, args, codec, sliding):
    env=os.environ.copy()
    for name in ('LLAMA_TEST_KV_RING','LLAMA_TEST_KV_Q8','LLAMA_TEST_KV_ROT4','LLAMA_TEST_KV_CODEC'):
        env.pop(name,None)
    env.update(C60_THREADS='2',LLAMA_TEST_FLASH='1',LLAMA_TEST_KV_CODEC=codec)
    if codec=='q8': env['LLAMA_TEST_KV_Q8']='1'
    elif codec in ('rot4','v-only'): env['LLAMA_TEST_KV_ROT4']=codec
    command=[runner,model,*args] if sliding else [runner,'-m',model,'-ngl','0',*args]
    p=subprocess.run(command,env=env,capture_output=True,text=True,check=True)
    match=re.search(r'CPU KV buffer size =\s*([\d.]+) MiB',p.stderr)
    if not match: raise RuntimeError('missing KV buffer size')
    row=dict(codec=codec,kv_mib=float(match[1]))
    if sliding:
        row.update(json.loads(p.stdout.splitlines()[-1]))
        row['decode_tps']=len(row['ids'])*1e9/(row['decode_ns']+row['evict_ns'])
    else:
        row['ids']=[int(t) for t in re.findall(r'^C60_TOKEN (\d+)$',p.stderr,re.M)]
        row['text']=p.stdout
        rate=re.search(r'(?m)^.*?:\s+eval time =.*?([\d.]+) tokens per second',p.stderr)
        if not rate or not row['ids']: raise RuntimeError('missing inference metrics')
        row['decode_tps']=float(rate[1])
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runner');p.add_argument('model');p.add_argument('--sliding',action='store_true')
    p.add_argument('--repeats',type=int,default=1)
    a=p.parse_args()
    modes=['fp16','q8','rot4','v-only']
    cases={str(w):[str(w),'32'] for w in (256,512)} if a.sliding else {k:['-n','32',v] for k,v in PROMPTS.items()}
    for name,args in cases.items():
        for rep in range(a.repeats):
            for codec in modes[rep%4:]+modes[:rep%4]:
                print(json.dumps(dict(case=name,repeat=rep,**run(a.runner,a.model,args,codec,a.sliding))),flush=True)
