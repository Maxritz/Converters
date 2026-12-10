"""Equal-window causal decode attention with shift-copy vs ring KV storage."""
import argparse
import json
import statistics
import time

import numpy as np


def benchmark(window, steps, repeats):
    # Qwen3 MoE GQA dimensions: eight KV heads, two queries per KV head.
    rng = np.random.default_rng(42+window)
    kv, groups, dim = 8, 2, 128
    keys, vals = [rng.standard_normal((kv,window,dim),dtype=np.float32) for _ in range(2)]
    incoming_k, incoming_v = [rng.standard_normal((steps,kv,dim),dtype=np.float32) for _ in range(2)]
    queries = rng.standard_normal((steps,kv,groups,dim),dtype=np.float32)
    scale = np.float32(dim**-0.5)

    def attention(q,k,v):
        # K already encodes absolute position (as after RoPE in a model).
        # With one query and a window containing only causal entries, attention
        # is invariant to a common permutation of K and V in exact arithmetic.
        score = (q @ k.transpose(0,2,1))*scale
        score -= score.max(axis=-1,keepdims=True)
        np.exp(score,out=score)
        score /= score.sum(axis=-1,keepdims=True)
        return score @ v

    def run(ring, validate=False):
        k, v = keys.copy(), vals.copy()
        pos = 0
        out=[]
        update=attn=0
        for i in range(steps):
            start=time.perf_counter_ns()
            if ring:
                k[:,pos]=incoming_k[i]
                v[:,pos]=incoming_v[i]
                pos=(pos+1)%window
            else:
                # Explicit bounded shift; copying keeps overlap semantics clear.
                k[:,:-1]=k[:,1:].copy()
                v[:,:-1]=v[:,1:].copy()
                k[:,-1]=incoming_k[i]
                v[:,-1]=incoming_v[i]
            middle=time.perf_counter_ns()
            o=attention(queries[i],k,v)
            end=time.perf_counter_ns()
            update+=middle-start
            attn+=end-middle
            if validate:
                out.append(o)
        return (update/steps/1e3,attn/steps/1e3), np.stack(out) if validate else None

    _,dense=run(False,True)
    _,ring=run(True,True)
    np.testing.assert_allclose(dense,ring,atol=3e-6,rtol=3e-5)
    trials=[[],[]]
    for rep in range(repeats):
        for i in ([0,1] if rep%2==0 else [1,0]):
            t,_=run(bool(i))
            trials[i].append(t)
    def stats(a):
        return dict(update_us=statistics.median(t[0] for t in a),
                    attention_us=statistics.median(t[1] for t in a),
                    total_us=statistics.median(sum(t) for t in a),trials_us=a)
    return dict(window=window,steps=steps,repeats=repeats,shift=stats(trials[0]),ring=stats(trials[1]),
                max_abs_error=float(np.max(np.abs(dense-ring))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--windows',nargs='+',type=int,default=[256,1024,4096])
    p.add_argument('--steps',type=int,default=256)
    p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args()
    print(json.dumps([benchmark(w,a.steps,a.repeats) for w in a.windows],indent=2))
