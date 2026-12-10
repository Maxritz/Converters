"""Compare native equal-window and near-equal-payload-budget KV caches."""
import json
import os
import re
import subprocess
import sys

if __name__ == '__main__':
    runner,model=sys.argv[1:]
    arms=[('fp16',1024),('q8_same_window',1024),('q8_near_same_bytes',1920)]
    for repeat in range(3):
        row=dict(repeat=repeat)
        for label,window in arms[repeat:]+arms[:repeat]:
            env=os.environ.copy()
            for key in ('LLAMA_TEST_KV_RING','LLAMA_TEST_KV_Q8'):
                env.pop(key,None)
            env['LLAMA_TEST_FLASH']='1'
            if label!='fp16': env['LLAMA_TEST_KV_Q8']='1'
            p=subprocess.run([runner,model,str(window),'48'],env=env,capture_output=True,text=True,check=True)
            row[label]=json.loads(p.stdout.splitlines()[-1])
            row[label]['cache_log']=[line for line in p.stderr.splitlines() if re.search(r'KV buffer size|size =.*cells.*streams|K \([fq]',line)]
        print(json.dumps(row),flush=True)
