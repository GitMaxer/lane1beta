"""Measured detached page read and same-layout sparse refresh comparisons."""
import argparse,json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from .bound_world import world,record
from .body import KnowledgeBody
from .readplan import ReadPlan
from .revision_refresh import RevisionMemory
from .sealed_read import SealedMemory
from .superposition import Memory

def elapsed(f):
    t=perf_counter_ns();r=f();return r,(perf_counter_ns()-t)/1e6

def run(n,seed=9413):
    w=world(seed,n)
    # Independent owners with identical external observations.
    body=KnowledgeBody.loads(w.body.dumps())
    m=Memory.acquire(w.body,("sense",),seed=seed)
    full=Memory.acquire(body,("sense",),seed=seed)
    assert m.generation==full.generation and m.pages==full.pages
    selected=[m.pages[i].slots[0].key for i in sorted({0,len(m.pages)//2,len(m.pages)-1})]
    plans=[ReadPlan.compile(m,key) for key in selected]
    seal,cold=elapsed(lambda:SealedMemory(m));a=[];b=[];count=0
    for i in range(120):
        plan=plans[i%len(plans)];key=plan.key
        if i%2:
            y,tb=elapsed(lambda:seal.recover(plan,key));x,ta=elapsed(lambda:plan.recover(m,key))
        else:
            x,ta=elapsed(lambda:plan.recover(m,key));y,tb=elapsed(lambda:seal.recover(plan,key))
        assert x==y;a.append(ta);b.append(tb);count+=1
    who=m.pages[0].slots[0].key[5];new={k:tuple(np.roll(p,1).tolist()) for k,p in w.states[who].items()}
    tracker=RevisionMemory(m)
    _,write_a=elapsed(lambda:record(tracker,"obs-"+who,who,new,1))
    _,write_b=elapsed(lambda:record(body,"obs-"+who,who,new,1))
    tracked,tr=elapsed(tracker.refresh);direct,dr=elapsed(full.refresh)
    assert tracked.memory.pages==direct.pages and tracked.memory.generation==direct.generation
    assert tracker.body.dumps()==body.dumps()
    inc,ti=elapsed(lambda:seal.reseal(tracked.memory));all_seal,tf=elapsed(lambda:SealedMemory(tracked.memory))
    for plan in plans:
        assert inc.recover(plan,plan.key)==all_seal.recover(plan,plan.key)==plan.recover(tracked.memory,plan.key)
    return dict(n=n,pages=len(m.pages),reads=count,old_ms_p50=float(np.median(a)),
                sealed_ms_p50=float(np.median(b)),old_ms_p95=float(np.quantile(a,.95)),
                sealed_ms_p95=float(np.quantile(b,.95)),seal_ms=cold,
                metadata=seal.allocation(),write_tracked_ms=write_a,write_direct_ms=write_b,
                refresh_tracked_ms=tr,refresh_direct_ms=dr,mode=tracked.mode,
                candidate_fact_reads=tracked.candidate_fact_reads,rebuilt_pages=tracked.rebuilt_pages,
                reused_pages=tracked.reused_pages,reseal_incremental_ms=ti,reseal_full_ms=tf,
                geometry_reused=inc.allocation()["reused_geometry"],exact=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[]
    for n in (12,192,768):
        row=run(n);rows.append(row);print(n,row["pages"],row["mode"],flush=True)
    a.out.write_text(json.dumps(dict(rows=rows,numpy=np.__version__,native_activation=False),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
