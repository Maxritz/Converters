"""Ablate phrase proposals and a fixed cycle draft cap on mixed Rot4 KV."""
import json
import os
import subprocess
import sys

if __name__ == '__main__':
    runner,model,book,prompts=sys.argv[1:]
    modes = {'trie':[], 'raga':['--raaga',book], 'tala':['--taala','3,2,2'],
             'raga_tala':['--raaga',book,'--taala','3,2,2']}
    env=dict(os.environ,C60_THREADS='2',LLAMA_TEST_KV_CODEC='v-only')
    for case,prompt in zip(('code','repeat','prose'),json.load(open(prompts))['test'],strict=True):
        for mode,flags in modes.items():
            p=subprocess.run([runner,model,prompt,'24','8','--trie',*flags],
                             env=env,capture_output=True,text=True)
            rows=[json.loads(x) for x in p.stdout.splitlines() if x.startswith('{')]
            if not rows or (p.returncode and all(r['parity'] for r in rows)):
                raise RuntimeError(p.stderr[-2000:])
            for row in rows:
                print(json.dumps(dict(case=case,mode=mode,**row)),flush=True)
