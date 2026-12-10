"""Paired native allocator vs modulo-slot fast path, same causal window."""
import json
import os
import subprocess
import sys

if __name__ == '__main__':
    runner, model = sys.argv[1:]
    for window in (256,1024):
        for repeat in range(3):
            row = dict(window=window,repeat=repeat)
            for mode in (('stock','ring') if repeat%2==0 else ('ring','stock')):
                env = os.environ.copy()
                env.pop('LLAMA_TEST_KV_RING',None)
                if mode=='ring':
                    env['LLAMA_TEST_KV_RING']='1'
                p = subprocess.run([runner,model,str(window),'48'],env=env,capture_output=True,text=True,check=True)
                row[mode] = json.loads(p.stdout.splitlines()[-1])
            print(json.dumps(row),flush=True)
