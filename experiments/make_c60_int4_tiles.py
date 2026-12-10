"""Materialize fixed selected MoE neurons as Q4_0 rows for the CPU tile test."""
import argparse
import struct

import gguf
import numpy as np

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model'); p.add_argument('capture'); p.add_argument('output')
    a = p.parse_args()
    r = gguf.GGUFReader(a.model)
    t = {x.name:x for x in r.tensors}
    def get(name):
        x=t[f'blk.0.ffn_{name}.weight']; return gguf.dequantize(x.data,x.tensor_type)
    g,u,d,router=map(get,('gate_exps','up_exps','down_exps','gate_inp'))
    e,width,h=g.shape
    assert width==96 and h%32==0
    k=r.get_field('qwen3moe.expert_used_count').contents()
    x=np.fromfile(a.capture,dtype='<f4').reshape(-1,h)
    x=x[np.linspace(0,len(x)-1,8,dtype=int)]
    s=x@router.T
    ids=np.argsort(s,axis=1)[:,-k:]
    probs=np.take_along_axis(s,ids,axis=1); probs=np.exp(probs-probs[:,-1:]); probs/=probs.sum(axis=1,keepdims=True)
    # Freeze one nested selection for every tile width.
    rank=np.argsort(np.abs(g[:,::7,:][:,:13][ids] @ x[:,None,:,None])[...,0],axis=-1)
    with open(a.output,'xb') as f:
        f.write(struct.pack('<4I',len(x),k,h,width)); x.tofile(f); probs.tofile(f)
        q=gguf.GGMLQuantizationType.Q4_0
        for n in (3,6,9,13):
            idx=(rank[...,-n:,None]*7+np.arange(7)).reshape(len(x),k,-1)
            idx=np.concatenate([idx,np.broadcast_to(np.arange(91,96),(len(x),k,5))],axis=-1)
            for w in (g,u,d.transpose(0,2,1)):
                gguf.quantize(np.ascontiguousarray(w[ids[:,:,None],idx]),q).tofile(f)
