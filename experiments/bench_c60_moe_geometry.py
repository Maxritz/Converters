"""Controlled 7-slot geometry sweep on Qwen3 MoE, layer zero."""
import argparse
import json
import statistics
import time

import gguf
import numpy as np

from experiments.bench_c60_moe_shapes import groups_for, silu


def coordinates():
    n = 91
    t = (np.arange(n)+0.5)/n
    a = np.arange(n)*np.pi*(3-np.sqrt(5))
    z = 1-2*t
    xy = np.sqrt(1-z*z)
    sphere = np.stack((xy*np.cos(a), xy*np.sin(a), z), axis=1)
    ring = lambda u: np.stack((np.cos(u), np.sin(u)), axis=1)
    hept = ring((np.arange(n)%7)*2*np.pi/7)*(0.25+0.75*(np.arange(n)//7)/12)[:,None]
    grid = np.stack(np.unravel_index(np.arange(n), (7,13)),axis=1)
    u = 2*np.pi*grid[:,0]/7
    v = 2*np.pi*grid[:,1]/13
    box = sphere/np.abs(sphere).max(axis=1, keepdims=True)
    u2 = (np.arange(45)+0.5)*2*np.pi/45
    v2 = (np.arange(46)+0.5)*2*np.pi/46
    return {
        'heptagon': hept, 'sphere': sphere, 'cube_surface': box,
        'octahedron_surface': sphere/np.abs(sphere).sum(axis=1,keepdims=True),
        'ring': ring(2*np.pi*t), 'disk': np.sqrt(t)[:,None]*ring(a),
        'square_grid': grid, 'triangular_grid': np.stack((grid[:,0]+.5*(grid[:,1]%2),grid[:,1]*np.sqrt(3)/2),axis=1),
        'rhombus_grid': np.stack((grid[:,0]+.5*grid[:,1],grid[:,1]*np.sqrt(3)/2),axis=1),
        'hex_grid': np.stack((grid[:,0]*1.5,(grid[:,1]+.5*(grid[:,0]%2))*np.sqrt(3)),axis=1),
        'cylinder': np.stack((np.cos(u),np.sin(u),z),axis=1),
        'cone': np.stack((t*np.cos(a),t*np.sin(a),t),axis=1),
        'torus': np.stack(((2+np.cos(v))*np.cos(u),(2+np.cos(v))*np.sin(u),np.sin(v)),axis=1),
        'oloid_rims': np.concatenate([np.stack((np.cos(u2),np.sin(u2),np.zeros_like(u2)),axis=1),
                                      np.stack((1+np.cos(v2),np.zeros_like(v2),np.sin(v2)),axis=1)]),
    }


def group(points):
    d = ((points[:,None]-points[None,:])**2).sum(axis=-1)
    remaining = np.ones(len(points),dtype=bool)
    out = []
    while remaining.any():
        seed = np.flatnonzero(remaining)[0]
        n = np.argsort(np.where(remaining,d[seed],np.inf),kind='stable')[:7]
        remaining[n] = False
        out.append(n)
    return np.array(out)


def run(path, scalar=False, fit_paths=(), test_paths=()):
    r = gguf.GGUFReader(path)
    if r.get_field('general.architecture').contents() != 'qwen3moe':
        raise ValueError('expected Qwen3 MoE')
    tensors = {t.name:t for t in r.tensors}
    def get(part):
        t = tensors[f'blk.0.ffn_{part}.weight']
        return gguf.dequantize(t.data,t.tensor_type)
    g,u,d,router = map(get,('gate_exps','up_exps','down_exps','gate_inp'))
    d = np.ascontiguousarray(d.transpose(0,2,1))
    e,width,h = g.shape
    assert width == 96
    k = r.get_field('qwen3moe.expert_used_count').contents()
    rng = np.random.default_rng(17)
    if bool(fit_paths) != bool(test_paths):
        raise ValueError('provide both fit and test captures')
    if set(fit_paths) & set(test_paths):
        raise ValueError('fit and test captures must be disjoint')
    def load(paths, n):
        parts = [np.fromfile(path, dtype='<f4').reshape(-1,h) for path in paths]
        a = np.concatenate(parts)
        if len(a) < n or not np.isfinite(a).all():
            raise ValueError('insufficient or non-finite capture rows')
        return a[rng.choice(len(a), n, replace=False)]
    fit = load(fit_paths,384) if fit_paths else rng.standard_normal((384,h),dtype=np.float32)
    test = load(test_paths,64) if test_paths else rng.standard_normal((64,h),dtype=np.float32)
    ridge = np.linalg.solve(fit@fit.T+10*np.eye(len(fit),dtype=np.float32),fit).T
    act = silu(fit@g.transpose(0,2,1))*(fit@u.transpose(0,2,1))
    remainder = [np.ascontiguousarray(a[:,91:]) for a in (g,u,d)]
    samples = []
    for x in test:
        s = router@x
        ids = np.argsort(s)[-k:][::-1]
        p = np.exp(s[ids]-s[ids[0]])
        samples.append((x,ids,p/p.sum()))
    def dense(x,ids,p):
        return sum(w*((silu(g[i]@x)*(u[i]@x))@d[i]) for i,w in zip(ids,p))
    ref = np.stack([dense(*s) for s in samples])
    configs = [('dense',96,dense)]
    indices = {'flat':np.arange(91).reshape(13,7), **{k:group(v) for k,v in coordinates().items()}}
    if scalar:
        indices = {name: indices[name] for name in ('flat','sphere','torus')}
        indices['coactivation'] = np.array([groups_for(a[:,:91],7) for a in act])
        integer = np.arange(91)
        for name, code in [('hypercube7',integer),('hypercube7_gray',integer^(integer>>1))]:
            indices[name] = group(((code[:,None] >> np.arange(7)) & 1).astype(np.float32))
        indices['tensor_grid_7x13'] = group(np.stack(np.unravel_index(integer,(7,13)),axis=1))
    else:
        indices['coactivation'] = np.array([groups_for(a[:,:91],7) for a in act])
    def make(index, count, packed, W):
        G,U,D = packed
        gr,ur,dr = remainder
        def evaluate(x,ids,p):
            result = np.zeros(h,dtype=np.float32)
            for i,w in zip(ids,p):
                result += w*((silu(gr[i]@x)*(ur[i]@x))@dr[i])
                chosen = range(13) if count == 13 else np.argsort(W[i]@x)[-count:]
                for j in chosen:
                    result += w*((silu(G[i,j]@x)*(U[i,j]@x))@D[i,j])
            return result
        return evaluate
    def make_batch(count, packed, W, gains=None):
        G,U,D = packed
        gr,ur,dr = remainder
        def evaluate(x,ids,p):
            if count == 13:
                chosen = np.broadcast_to(np.arange(13),(len(ids),13))
            else:
                scores = W[ids] @ x
                if gains is not None:
                    scores = np.abs(scores)*gains[ids]
                chosen = np.argsort(scores,axis=1)[:,-count:]
            ii = ids[:,None]
            ga,up,down = G[ii,chosen],U[ii,chosen],D[ii,chosen]
            y = ((silu(ga @ x)*(up @ x))[...,None,:] @ down).sum(axis=1)[:,0,:]
            y += ((silu(gr[ids]@x)*(ur[ids]@x))[:,None,:] @ dr[ids])[:,0,:]
            return p @ y
        return evaluate
    for name,index in indices.items():
        index = np.broadcast_to(index,(e,13,7))
        assert np.all(np.sort(index.reshape(e,-1),axis=1)==np.arange(91))
        packed = [np.ascontiguousarray(a[np.arange(e)[:,None,None],index]) for a in (g,u,d)]
        W = np.empty((e,13,h),dtype=np.float32)
        for i in range(e):
            targets = np.log(np.linalg.norm(act[i][:,index[i]].transpose(1,0,2)@packed[2][i],axis=-1).T+1e-6)
            W[i] = (ridge@(targets-targets.mean(axis=0))).T
        full = make(index,13,packed,W)
        np.testing.assert_allclose(np.stack([full(*s) for s in samples]),ref,rtol=2e-4,atol=2e-4)
        if scalar:
            # One projection and one scalar gain per group. Pick the neuron
            # with largest fit RMS contribution as the group's representative.
            rep = np.empty((e,13,h),dtype=np.float32)
            gain = np.empty((e,13),dtype=np.float32)
            for i in range(e):
                rms = np.linalg.norm(act[i][:,index[i]],axis=0)*np.linalg.norm(packed[2][i],axis=-1)
                chosen = np.argmax(rms,axis=-1)
                rep[i] = packed[0][i,np.arange(13),chosen]
                gain[i] = rms.sum(axis=-1)/np.maximum(np.linalg.norm(rep[i],axis=-1),1e-8)
            np.testing.assert_allclose(np.stack([make_batch(13,packed,rep,gain)(*s) for s in samples]),
                                       ref,rtol=2e-4,atol=2e-4)
            for count in (3,6,9):
                configs.extend([(name+'_learned_loop',5+7*count,make(index,count,packed,W)),
                                (name+'_learned_batch',5+7*count,make_batch(count,packed,W)),
                                (name+'_scalar_batch',5+7*count,make_batch(count,packed,rep,gain))])
        else:
            for count in (3,6,9):
                configs.append((name,5+7*count,make(index,count,packed,W)))
    timings = [[] for _ in configs]
    for _ in range(3):
        for j in rng.permutation(len(configs)):
            start = time.perf_counter_ns()
            for s in samples:
                configs[j][2](*s)
            timings[j].append((time.perf_counter_ns()-start)/len(samples)/1e6)
    rows = []
    for (shape,n,fn),t in zip(configs,timings):
        y = np.stack([fn(*s) for s in samples])
        rows.append(dict(shape=shape,neurons=n,median_ms=statistics.median(t),
                         relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),repeats_ms=t))
    return dict(layer=0,routed_experts=k,fit=len(fit),test=len(test),
                inputs='captured' if fit_paths else 'synthetic',
                fit_documents=[str(p).split('/')[-1] for p in fit_paths],
                test_documents=[str(p).split('/')[-1] for p in test_paths],rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('--scalar',action='store_true',help='compare scalar representatives and batched group math')
    p.add_argument('--fit-capture', nargs='+', default=[])
    p.add_argument('--test-capture', nargs='+', default=[])
    args = p.parse_args()
    print(json.dumps(run(args.model,args.scalar,args.fit_capture,args.test_capture),indent=2))
