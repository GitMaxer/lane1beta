"""Equal information/code-width comparison, including known coordinate losses.
Ordinary exact flat-coded memory is strongest speed control; random binding
can only earn deployment if it has separate measured benefits.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import world,record
from ..hkb.contract import Query
from ..hkb.superposition import address,values,LIMIT
from .memory import TangentMemory,design,free,_layout
from .plan import PagePlan,read_batch
from .walsh import GramPlan
from .orthogonal import OrthoMemory

SEEDS=(9771,9773,9781)
def timed(f,n=3):
    ts=[];r=None
    for _ in range(n):
        t=time.perf_counter_ns();r=f();ts.append((time.perf_counter_ns()-t)/1e6)
    return r,{"median_ms":float(np.median(ts)),"p95_ms":float(np.quantile(ts,.95))}
def recover_erased(a,v,live,truth):
    if live.sum()<a.shape[1]:return None
    d=a[live];y=v[live];x,_,rank,s=np.linalg.lstsq(d,y,rcond=1e-12)
    if rank!=a.shape[1] or s[-1]<=0 or s[0]>LIMIT*s[-1] or np.max(np.abs(d@x-y))>1e-8:return None
    return float(np.max(np.abs(x-truth)))
def panel(seed,width,n):
    w=world(seed,n)
    t,tb=timed(lambda:TangentMemory.acquire(w.body,("sense",),width=width,seed=seed));o,ob=timed(lambda:OrthoMemory.acquire(w.body,("sense",),width=width,seed=seed))
    ks=tuple(address(Query.parse(q)) for q in w.queries.values())
    (tr,tt)=timed(lambda:read_batch(t,ks));(orr,ot)=timed(lambda:o.read_batch(ks))
    plans=tuple(PagePlan.compile(t,p,lean=True) for p in t.pages)
    _,pt=timed(lambda:read_batch(t,ks,plans))
    gp=tuple(GramPlan.compile(t,p) for p in t.pages)
    def gram_batch():
        return {k:v for p,c in zip(t.pages,gp,strict=True) for k,v in c.recover(t,p)[1].items()}
    _,gt=timed(gram_batch)
    maxerr=max(float(np.max(np.abs(values(tr[k][1])-values(orr[k][1])))) for k in ks)
    # Strictly same slot/mask layout, equal width and independent DOFs; no
    # aggregate over unpaired pages. Both use the same erasure masks.
    by_layout={_layout(p.slots):p for p in o.pages};rng=np.random.default_rng(seed+width+n)
    rows=[]
    for p in t.pages:
        q=by_layout.get(_layout(p.slots))
        if q is None:continue
        a=design(p.slots,width,seed);d=q.design(seed)
        truth=np.concatenate([free(tr[s.key][1]) for s in p.slots])
        assert a.shape==d.shape and np.max(np.abs(a@truth-p.vector))<1e-8 and np.max(np.abs(d@truth-q.vector))<1e-8
        for frac in (.125,.25,.375,.5):
            for trial in range(4):
                live=np.ones(width,dtype=bool);live[rng.choice(width,int(width*frac),replace=False)]=False
                rows.append(dict(frac=frac,trial=trial,dof=a.shape[1],random=recover_erased(a,p.vector,live,truth),
                                 orthogonal=recover_erased(d,q.vector,live,truth)))
    return dict(seed=seed,width=width,n=n,random_allocation=t.allocation(),orthogonal_allocation=o.allocation(),
                max_error=maxerr,random_build=tb,orthogonal_build=ob,random_batch=tt,
                orthogonal_batch=ot,lean_batch=pt,gram_batch=gt,paired_erasure_rows=rows,
                lean_plan_bytes=sum(p.nbytes() for p in plans),gram_plan_bytes=sum(p.nbytes() for p in gp))
def main(path):
    out=[]
    for seed in SEEDS:
        for width in (256,512):
            for n in (16,32,40,64):
                r=panel(seed,width,n);out.append(r);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
                print(seed,width,n,r["max_error"],r["random_batch"]["median_ms"],r["orthogonal_batch"]["median_ms"],flush=True)
if __name__=="__main__":main(sys.argv[1])
