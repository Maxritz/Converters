"""Physical CPU tile sweep with identical fixed routed weights per token."""
import argparse
import json
import statistics
import time

import gguf
import numpy as np

from experiments.bench_c60_moe_shapes import silu


def run(model, captures):
    reader = gguf.GGUFReader(model)
    if reader.get_field('general.architecture').contents() != 'qwen3moe':
        raise ValueError('expected Qwen3 MoE')
    ts = {t.name: t for t in reader.tensors}
    def get(name):
        t = ts[f'blk.0.ffn_{name}.weight']
        return gguf.dequantize(t.data, t.tensor_type)
    gate, up, down, router = map(get, ('gate_exps','up_exps','down_exps','gate_inp'))
    down = np.ascontiguousarray(down.transpose(0,2,1))
    experts, width, hidden = gate.shape
    assert width == 96
    k = reader.get_field('qwen3moe.expert_used_count').contents()
    rng = np.random.default_rng(17)
    source = np.concatenate([np.fromfile(f,dtype='<f4').reshape(-1,hidden) for f in captures])
    x = source[rng.choice(len(source),8,replace=False)]
    score = x @ router.T
    ids = np.argsort(score,axis=1)[:,-k:][:,::-1]
    score = np.take_along_axis(score,ids,axis=1)
    p = np.exp(score-score[:,:1]); p /= p.sum(axis=1,keepdims=True)
    # Freeze selections from one representative per seven-neuron flat group.
    rep = gate[:,np.arange(0,91,7)]
    s = np.abs((rep[ids] @ x[:,None,:,None])[...,0])
    rows=[]
    for count in (3,6,9,13):
        picked = np.sort(np.argsort(s,axis=-1)[...,-count:],axis=-1)
        idx = (picked[...,None]*7+np.arange(7)).reshape(len(x),k,-1)
        idx = np.concatenate([idx,np.broadcast_to(np.arange(91,96),(len(x),k,5))],axis=-1)
        active = idx.shape[-1]
        def pack(tile):
            n = (active+tile-1)//tile
            blocks=[]
            for a in (gate,up,down):
                v = np.zeros((len(x),k,n*tile,hidden),dtype=np.float32)
                v[:,:,:active] = a[ids[:,:,None],idx]
                blocks.append(v.reshape(len(x),k,n,tile,hidden))
            return blocks
        def call(arrays, sl):
            g,u,d = [a[sl] for a in arrays]
            z = x[sl,None,None,:,None]
            a = silu((g@z)[...,0])*(u@z)[...,0]
            y = (a[...,None,:]@d)[...,0,:].sum(axis=2)
            return (p[sl,None,:]@y)[:,0,:]
        # Dense reference uses native expert order, but the same batched FP32 math.
        dense = [np.ascontiguousarray(a[ids][:,:,None]) for a in (gate,up,down)]
        ref = call(pack(active),slice(None))
        full = call(dense,slice(None))
        error = float(np.linalg.norm(ref-full)/np.linalg.norm(full))
        if active == width:
            np.testing.assert_allclose(ref,full,atol=2e-4,rtol=2e-4)
        for batch in (1,8):
            configs = [(0,dense)] if count == 3 else []
            configs += [(tile,pack(tile)) for tile in (7,8,16,32)]
            timing=[[] for _ in configs]
            for _ in range(9):
                for j in rng.permutation(len(configs)):
                    _,a = configs[j]
                    start=time.perf_counter_ns()
                    for i in range(0,len(x),batch):
                        call(a,slice(i,i+batch))
                    timing[j].append((time.perf_counter_ns()-start)/len(x)/1e6)
            for (tile,a), times in zip(configs,timing):
                out=call(a,slice(None))
                if tile:
                    np.testing.assert_allclose(out,ref,atol=2e-4,rtol=2e-4)
                rows.append(dict(tile=tile or 'dense', active=active if tile else width,batch=batch,
                                 slots=a[0].shape[2]*a[0].shape[3], relative_l2=error if tile else 0.0, median_ms=statistics.median(times), repeats_ms=times))
    return dict(inputs=len(x),experts=dict(total=experts,routed=k),rows=rows,
                timing_scope='in-memory FP32 compute only; routing and per-input packing excluded')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('capture',nargs='+')
    a=p.parse_args()
    print(json.dumps(run(a.model,a.capture),indent=2))
