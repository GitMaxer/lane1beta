"""Independent overlap check against the newly arrived Wave15B implementation.
Same owner, same width/seed, source registry, affine density and cue.
Only page-decode kernels are timed for affine (no mismatch in authority checks).
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import world,record
from ..hkb.superposition import Memory,values
from ..hkb.affine_capacity import AffineMemory
from ..hkb.content_bound import bounded_search
from ..hkb.content_scalar import SearchGeometry
from ..hkb.sealed_read import SealedMemory
from ..hkb.contract import Query
from ..hkb.lattice import Field
from ..hkb.bound_world import HOME
from .memory import TangentMemory,design,_layout,_CENTER
from .orthogonal import OrthoMemory
from .manifold import fit,ManifoldMemory
from .manifold_world import calibration,held
from .content import search
from .index_plan import IndexPlan

def timed(f,n=3):
    ts=[];o=None
    for _ in range(n):
        t=time.perf_counter_ns();o=f();ts.append((time.perf_counter_ns()-t)/1e6)
    return o,float(np.median(ts))
def affine_panel(seed,width,n):
    w=world(seed,n)
    a,at=timed(lambda:AffineMemory.acquire(w.body,("sense",),width=width,seed=seed,mode="dense"))
    b,bt=timed(lambda:AffineMemory.acquire(w.body,("sense",),width=width,seed=seed,mode="balanced"))
    m,mt=timed(lambda:TangentMemory.acquire(w.body,("sense",),width=width,seed=seed))
    o,ot=timed(lambda:OrthoMemory.acquire(w.body,("sense",),width=width,seed=seed))
    decode=lambda pages:{k:f for p in pages for k,f in p.decode(seed).items()}
    x,ax=timed(lambda:decode(a.blocks));y,mx=timed(lambda:decode(m.pages));z,ox=timed(lambda:decode(o.pages))
    err=max(max(float(np.max(abs(values(x[k])-values(r[k])))) for k in x) for r in (y,z))
    # Centered and uncentered signals differ by deterministic center only.
    by_layout={_layout(p.slots):p for p in a.blocks};matches=0;offset_errors=[]
    for p in m.pages:
        q=by_layout.get(_layout(p.slots))
        if q is None:continue
        offset=sum(s.columns(width,seed)@np.tile(_CENTER,s.mask.bit_count()) for s in p.slots)
        offset_errors.append(float(np.max(abs(q.vector-offset-p.vector))));matches+=1
    state={i:tuple(np.roll(v,1)) for i,v in w.states["held-0"].items()};record(w.body,"obs-held-0","held-0",state,1)
    aa,ar=timed(a.refresh);mm,mr=timed(m.refresh);oo,orr=timed(o.refresh)
    xa,ym,zo=decode(aa.blocks),decode(mm.pages),decode(oo.pages)
    update_err=max(max(float(np.max(abs(values(xa[k])-values(r[k])))) for k in xa) for r in (ym,zo))
    return dict(seed=seed,width=width,n=n,affine=a.allocation(),balanced=b.allocation(),tangent=m.allocation(),orthogonal=o.allocation(),
                build_ms=[at,bt,mt,ot],decode_ms=[ax,mx,ox],max_error=err,matched_layouts=matches,offset_max=max(offset_errors or [0.]),
                update_ms=[ar,mr,orr],update_error=update_err)
def search_panel(seed,width,n):
    b,s,q=held(seed,n,.25);chart=fit(calibration(seed),HOME,"sense")
    stock=Memory.acquire(b,("sense",),width=width,seed=seed);seal,st=timed(lambda:SealedMemory(stock),1)
    geometry,gt=timed(lambda:SearchGeometry(seal),1)
    m=ManifoldMemory.acquire(b,("sense",),(chart,),width=width,seed=seed);plan,it=timed(lambda:IndexPlan.compile(m),1)
    rng=np.random.default_rng(seed+width);rows=[]
    for who in rng.choice(list(s),12,replace=False):
        cue=Field(tuple(sorted((i,level,p) for i,(level,p) in s[who].items())))
        args=(HOME,"sense","agent","patient",cue)
        a,at=timed(lambda:bounded_search(seal,*args,geometry=geometry,max_pages=256),1)
        r,rt=timed(lambda:search(m,*args,index_plan=plan,max_pages=256),1)
        a=a.result;aa={h.address:h.distance for h in a.hits};rr={h.address:h.distance for h in r.hits}
        rows.append(dict(parity=(a.status,a.candidate,a.tied,set(aa))==(r.status,r.candidate,r.tied,set(rr)),
                         max_error=max([abs(aa[k]-rr[k]) for k in set(aa)&set(rr)] or [0.]),affine_scalar_ms=at,
                         manifold_direct_ms=rt,scalar_pages=a.decoded_pages,manifold_pages=r.decoded_pages))
    return dict(seed=seed,width=width,n=n,stock=stock.allocation(),manifold=m.allocation(),seal_ms=st,
                scalar_compile_ms=gt,index_ms=it,index_bytes=plan.nbytes(),rows=rows)
def main(path):
    out={"baseline":"628fcd3629fce8ec6c88250eb436b047b6cee8fd","affine":[],"search":[]};dest=Path(path)
    for seed in (10313,10321):
        for w in (256,512):
            out["affine"].append(affine_panel(seed,w,128));out["search"].append(search_panel(seed,w,256))
            dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
            print(seed,w,"complete",flush=True)
if __name__=="__main__":main(sys.argv[1])
