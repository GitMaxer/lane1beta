"""Repeated revision-only controls, independent seeds and no future layout fitting."""
from pathlib import Path
from time import perf_counter
import json
from .budget_pages_benchmark import make,alloc
from .budget_pages import BudgetMemory,_geometry
from .hybrid_pages import HybridMemory
from .superposition import Memory
from .bound_world import record
from .hybrid_benchmark import pages,key,flat,assess,FlatMemory


def run(seed):
    b,states,places,_=make(seed,'sparse_skew')
    keys=[key(w,places[w]) for w in states]
    stock=Memory.acquire(b,('sense',),width=256,seed=seed)
    cap=alloc(stock)['total']+2048
    model={'stock':stock,'hybrid':HybridMemory.acquire(b,('sense',),width=256,seed=seed,load_fraction=.90),'planner':BudgetMemory.acquire(b,('sense',),budget=cap,seed=seed),'flat':FlatMemory(b,keys)}
    rows=[];revisions={w:0 for w in states}
    for i,who in enumerate(('datum-00','datum-12','datum-23','datum-00','datum-12','datum-23')):
        revisions[who]+=1
        states[who]={j:(p[1],p[2],p[0]) for j,p in states[who].items()}
        record(b,'obs-'+who,who,states[who],revision=revisions[who],place=places[who])
        expected=flat(b,keys)
        for name,old in model.items():
            prev=_geometry.cache_info();t=perf_counter();new=FlatMemory(b,keys) if name=='flat' else old.refresh();ms=(perf_counter()-t)*1000
            row=dict(seed=seed,step=i,name=name,who=who,update_ms=ms,geometry_miss_delta=_geometry.cache_info().misses-prev.misses,allocation=alloc(new),score=assess(new,expected,keys))
            if name!='flat':row['reused']=sum(any(p is q for q in pages(old)) for p in pages(new))
            rows.append(row);model[name]=new
    return rows

if __name__=='__main__':
    result=[row for seed in (19301,19309,19319) for row in run(seed)]
    Path(__file__).with_name('budget_revision_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('rows',len(result))
