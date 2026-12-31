import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,ROLES
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from experiments.knowledge_core_unification.hkb.content_bound import bounded_search
from .search import search,compile_plans
from .test_search import cue,compare
SEEDS=(10079,10091,10093)


def timing(f,n=3):
    out=[]
    for _ in range(n):
        start=time.perf_counter_ns();f();out.append((time.perf_counter_ns()-start)/1e6)
    return statistics.median(out)


def run():
    rows=[]
    for seed in SEEDS:
        w=world(seed,96);rng=np.random.default_rng(seed+731)
        for width in (256,512):
            m=Memory.acquire(w.body,('sense',),width=width,seed=seed);s=SealedMemory(m)
            start=time.perf_counter_ns();p=compile_plans(s);compile_ms=(time.perf_counter_ns()-start)/1e6
            for j,state in enumerate(list(w.states.values())[:6]):
                c=cue(state if j%2==0 else {i:tuple(.55*np.array(v)+.45*rng.dirichlet(np.ones(3))) for i,v in state.items()})
                for top,margin in ((4,.01),(4,.15)):
                    kw=dict(top_k=top,min_margin=margin,max_score=.4,max_pages=64)
                    base=lambda:bounded_search(s,HOME,'sense',*ROLES,c,**kw)
                    new=lambda:search(s,p,HOME,'sense',*ROLES,c,**kw)
                    ref=base();res=new();assert compare(ref.result,res.result)
                    row=dict(seed=seed,width=width,query=j,margin=margin,status=res.result.status,tied=res.result.tied,
                             exact_parity=True,stock_pages=ref.result.decoded_pages,planned_pages=res.planned_pages,
                             exact_pages=res.exact_pages,refined_pages=res.refined_pages,considered=res.considered_pages,
                             stock_ms=timing(base),new_ms=timing(new),compile_ms=compile_ms,
                             plan_bytes=sum(q.nbytes() for q in p if q is not None),memory=m.allocation())
                    rows.append(row)
                    print(seed,width,j,margin,res.planned_pages,res.refined_pages,round(row['stock_ms'],2),round(row['new_ms'],2),flush=True)
    return dict(scope='Wave15A actual sealed search vs layout-only approximate plus exact refinement; no authority or native activation',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
