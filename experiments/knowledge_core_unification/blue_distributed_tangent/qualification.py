"""Fresh final verification against exact Wave15A source, after all hardening.
Single CPU thread; timing is wall-clock and machine-specific.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.superposition import address,values
from ..hkb.contract import Query
from ..hkb.lattice import Field
from . import benchmark as tangent
from . import coupled_benchmark as coupled
from . import compiled_benchmark as compiled
from . import walsh_benchmark as walsh
from . import orthogonal_benchmark as orthogonal
from . import manifold_benchmark as manifold
from . import union_benchmark as union
from . import content_benchmark as content
from .manifold import fit,ManifoldMemory
from .manifold_world import calibration,held,write,draw
from .manifold_union import fit_union
from .union_world import calibration as union_cal,held as union_held
from .content import search
from .index_plan import IndexPlan
from .adaptive import AdaptiveMemory

def timing_panel(seed,width,n):
    c=fit(calibration(seed),HOME,"sense");b,s,q=held(seed,n,.25)
    m=ManifoldMemory.acquire(b,("sense",),(c,),width=width,seed=seed)
    plan=IndexPlan.compile(m,max_bytes=1<<20);rng=np.random.default_rng(seed+width);rows=[]
    for who in rng.choice(list(s),12,replace=False):
        cue=Field(tuple(sorted((i,level,p) for i,(level,p) in s[who].items())))
        args=(m,HOME,"sense","agent","patient",cue)
        results={};times={}
        # Counterbalance ordering across queries; no cold-cache favoritism.
        modes=("scalar","vectorized","indexed") if len(rows)%2==0 else ("indexed","vectorized","scalar")
        for mode in modes:
            t=time.perf_counter_ns()
            v=search(*args,prune=False,max_pages=256,vectorized=mode!="scalar",
                     index_plan=plan if mode=="indexed" else None)
            times[mode]=(time.perf_counter_ns()-t)/1e6;results[mode]=v
        ref=results["scalar"];a={h.address:h.distance for h in ref.hits}
        e=0.;parity=True
        for other in (results["vectorized"],results["indexed"]):
            d={h.address:h.distance for h in other.hits}
            parity &= (ref.status,ref.candidate,ref.tied,set(a))==(other.status,other.candidate,other.tied,set(d))
            e=max(e,max([abs(a[k]-d[k]) for k in set(a)&set(d)] or [0.]))
        rows.append(dict(parity=bool(parity),max_error=e,times=times))
    return dict(seed=seed,width=width,n=n,rows=rows,index_bytes=plan.nbytes(),page_count=len(m.pages))
def main(path):
    out={"baseline":"85c89ffaa4e5ab9a5a87ce99d39e29b1ee55727c"}
    dest=Path(path)
    def save(name,data):
        out[name]=data;dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
        print(name,"complete",flush=True)
    save("tangent",[tangent.panel(10091,w,40) for w in (256,512)])
    save("coupled",coupled.bench(10093))
    save("compiled",[compiled.panel(10097,w) for w in (256,512)])
    save("walsh",[walsh.panel(10103,w,"mixed") for w in (256,512)])
    save("orthogonal",[orthogonal.panel(10111,w,32) for w in (256,512)])
    b=calibration(10121);c=fit(b,HOME,"sense");b,s,q=held(10121,256,.25)
    save("manifold",[manifold.panel(10121,w,256,.25,c,b,s,q) for w in (256,512)])
    b=union_cal(10127);g=fit(b,HOME,"sense");u=fit_union(b,HOME,"sense",seed=10137)
    b,s,q=union_held(10127,256,.25)
    save("union",dict(calibration=list(u.receipts),panels=[union.panel(10127,w,256,.25,g,u,b,q) for w in (256,512)]))
    save("content",[content.panel(10133,w,256,.25,p) for w in (256,512) for p in (False,True)])
    save("scale_index",[timing_panel(seed,w,n) for seed in (10141,10151) for w in (256,512) for n in (256,1024,1536)])
    c=fit(calibration(10159),HOME,"sense");adaptive=[]
    for n,tail in ((32,0.),(128,0.),(128,1.),(256,.25)):
        b,s,q=held(10159,n,tail);m=AdaptiveMemory.acquire(b,("sense",),(c,))
        adaptive.append(dict(n=n,tail=tail,decision=m.decision.__dict__,allocation=m.allocation()))
    save("adaptive",adaptive)
if __name__=="__main__":main(sys.argv[1])
