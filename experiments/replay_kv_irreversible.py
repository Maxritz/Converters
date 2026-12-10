"""Causal page-admission replay on a full-context llama.cpp trace.

Scores are teacher-forced reference attention, not counterfactual logits.
An evicted page is never eligible for selection again.
"""
import argparse
import json
from pathlib import Path

from experiments.kv_shell_policy import tier, update_mass

PAGE=32


def replay(masses,budget,mode,phase=0):
    keep=set()
    evicted=set()
    ema={}
    total=0.0
    postfull=0.0
    postcount=0
    hits=0
    for pos, weights in enumerate(masses):
        page=pos//PAGE
        if pos%PAGE==0:
            keep.add(page)
            ema[page]=0
            recent={p for p in keep if page-p <= 2}
            other=keep-recent
            if mode=='recent':
                order=sorted(other,reverse=True)
            elif mode=='ema':
                order=sorted(other,key=lambda p:(-ema[p],-p))
            elif mode=='c_tala':
                # Equal-capacity local control: prefer recent completed anga boundaries.
                # Fixed synthetic phase; not an annotated musical trace.
                order=sorted(other,key=lambda p:((p-phase)%7 not in (0,3,5),-p))
            else:
                anchors=sorted((p for p in other if (p-phase)%16==0),reverse=True)[:min(2,budget-len(recent))]
                order=anchors+sorted(other-set(anchors),key=lambda p:(tier(page-p,ema[p]),-ema[p],-p))
            new=recent|set(order[:budget-len(recent)])
            evicted.update(keep-new)
            for p in keep-new:
                del ema[p]
            keep=new
            assert keep.isdisjoint(evicted) and len(keep)<=budget
        captured=sum(weights[p] for p in keep)
        total+=captured
        hits+=int(max(range(len(weights)),key=weights.__getitem__) in keep)
        if page>=budget:
            postfull+=captured
            postcount+=1
        # Resident-only teacher-forced scores, renormalized over available keys.
        # This approximates masked attention on fixed Q/K; it cannot capture drift.
        for p in keep:
            ema[p]=update_mass(ema[p],round(65535*weights[p]/captured) if captured else 0)
    return dict(attention_mass=total/len(masses),postfull_mass=postfull/postcount if postcount else None,
                top_page_hit_rate=hits/len(masses),evicted_pages=len(evicted),miss_reloads=0)


def run(trace, off):
    records=[json.loads(x) for x in Path(trace).read_text().splitlines()]
    observed=records.pop()
    control=json.loads(Path(off).read_text().splitlines()[-1])
    assert len(records)==observed['tokens']==control['tokens']
    for i,r in enumerate(records):
        assert r['pos']==i and len(r['mass'])==i//PAGE+1 and abs(sum(r['mass'])-1)<1e-4
    masses=[r['mass'] for r in records]
    return dict(trace=Path(trace).name,tokens=len(masses),observer=dict(
        trace_ms=observed['elapsed_ms'],off_ms=control['elapsed_ms'],
        matched_argmax=sum(a==b for a,b in zip(observed['argmax'],control['argmax']))),
        budgets=[dict(pages=b,fp16_kv_payload_bytes=b*PAGE*28*8*128*2*2,
                      policies={name:replay(masses,b,mode,phase) for name,mode,phase in (
                          ('recent','recent',0),('heavy_ema','ema',0),('c_page_clock','c_tala',0),
                          ('c_shifted','c_tala',3),('h_anchor','h_tala',0),('h_shifted','h_tala',7))}) for b in (4,8,12)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace');p.add_argument('observer_off')
    a=p.parse_args()
    print(json.dumps(run(a.trace,a.observer_off),indent=2))
