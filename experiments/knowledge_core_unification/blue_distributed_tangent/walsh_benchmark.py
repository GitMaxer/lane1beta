"""Fresh variable-density pages; matrix-free Walsh adjoint and XOR Gram.
All values through actual HKB Atlas, no native activation. Cache is layout-only.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import ROLES,record,read_packet
from ..hkb.superposition import values
from .memory import TangentMemory,design
from .plan import PagePlan
from .walsh import GramPlan,conjugate_gradient,gram,layout_of,_layout_arrays

SEEDS=(9741,9743,9749)
FORMS=("sparse4","mixed","dense64")
def create(seed,form):
    rng=np.random.default_rng(seed);n=4 if form=="dense64" else 32
    states={}
    for i in range(n):
        k=4 if form=="sparse4" else 64 if form=="dense64" else int(rng.integers(1,17))
        state={int(j):tuple(rng.dirichlet(np.ones(3))) for j in rng.choice(64,k,replace=False)}
        if 9 in state:state[9]=(1/3,1/3,1/3)
        states[f"held-{i}"]=state
    body=KnowledgeBody("walsh-geometry",[*states,"sensor"],{"sense":ROLES},deep_limit=4096)
    for who,state in states.items():record(body,"obs-"+who,who,state)
    return body
def timed(f,n=3):
    ts=[];r=None
    for _ in range(n):
        t=time.perf_counter_ns();r=f();ts.append((time.perf_counter_ns()-t)/1e6)
    return r,{"median_ms":float(np.median(ts)),"p95_ms":float(np.quantile(ts,.95))}
def panel(seed,width,form):
    b=create(seed,form);m=TangentMemory.acquire(b,("sense",),width=width,seed=seed)
    out=[]
    for page in m.pages:
        a=design(page.slots,width,seed);g=gram(width,seed,layout_of(page))
        diff=float(np.max(np.abs(g-a.T@a)));ref=page.decode(seed)
        lean,t0=timed(lambda:PagePlan.compile(m,page,lean=True))
        gp,t1=timed(lambda:GramPlan.compile(m,page))
        (s,d),td=timed(lambda:lean.recover(m,page));assert s=="recovered"
        (s,actual),tg=timed(lambda:gp.recover(m,page));assert s=="recovered"
        (ss,cg,iters),tc=timed(lambda:conjugate_gradient(m,page),1)
        err=lambda x:None if x is None else max(float(np.max(np.abs(values(x[k])-values(ref[k])))) for k in ref)
        signs,indices,ranges,n=_layout_arrays(width,seed,layout_of(page))
        # Content-free workspace array bytes; Python metadata overhead excluded.
        cache_bytes=signs.nbytes+sum(i.nbytes for i in indices)
        out.append(dict(slots=len(page.slots),dof=n,gram_error=diff,
                        lean_error=err(d),gram_read_error=err(actual),cg_error=err(cg),cg_status=ss,cg_iters=iters,
                        lean_bytes=lean.nbytes(),gram_bytes=gp.nbytes(),layout_cache_array_bytes=cache_bytes,
                        lean_compile=t0,gram_compile=t1,lean_recover=td,gram_recover=tg,cg_recover=tc))
    return dict(seed=seed,width=width,form=form,pages=out)
def main(path):
    out=[]
    for seed in SEEDS:
        for width in (256,512):
            for form in FORMS:
                r=panel(seed,width,form);out.append(r);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
                print(seed,width,form,len(r["pages"]),max(p["gram_read_error"] for p in r["pages"]),
                      [p["cg_status"] for p in r["pages"]],flush=True)
if __name__=="__main__":main(sys.argv[1])
