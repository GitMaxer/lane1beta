"""Exact replay of wave2 cold layout and source lifecycle; no retuning."""
from time import perf_counter
from pathlib import Path
import json
from .budget_pages_benchmark import make,alloc,SEEDS
from .budget_pages import BudgetMemory,_geometry
from .fast_budget_pages import FastBudgetMemory
from .superposition import Memory
from .bound_world import record
from .hybrid_benchmark import key,flat,assess


def run(seed,regime,objective):
    b,states,places,receipts=make(seed,regime)
    budget=min(alloc(Memory.acquire(b,('sense',),width=w,seed=seed))['total'] for w in (256,512))
    probes=[key(who,places[who]) for who in states];places['new-small']=('lab','rare-new',7);places['new-wide']=('archive','new',7)
    probes += [key(who,places[who]) for who in ('new-small','new-wide')]+[key('datum-00',('lab','wrong',7))]
    result={}
    _geometry.cache_clear();t=perf_counter();old=BudgetMemory.acquire(b,('sense',),budget=budget,seed=seed,optimize=objective);baseline=perf_counter()-t
    t=perf_counter();new=FastBudgetMemory.acquire(b,('sense',),budget=budget,seed=seed,optimize=objective);fast=perf_counter()-t
    e=flat(b,probes);assert old.generation==new.generation and old.blocks==new.blocks
    result['initial']=dict(baseline_s=baseline,fast_s=fast,generation=new.generation,alloc=alloc(new),score=assess(new,e,probes),cache=new.planning_accounting())
    change='datum-02';state={j:tuple(reversed(p)) for j,p in states[change].items()}
    record(b,'obs-'+change,change,state,revision=1,place=places[change])
    record(b,'obs-new-small','new-small',{9:(.2,.3,.5),13:(0,1,0)},place=places['new-small'])
    record(b,'obs-new-wide','new-wide',{j:(.2,.3,.5) for j in range(24 if regime=='mixed' else 6)},place=places['new-wide'])
    for phase in ('growth','revocation'):
        if phase=='revocation':
            for receipt in receipts['datum-03']:b.revoke(receipt)
        t=perf_counter();old=old.refresh();baseline=perf_counter()-t
        t=perf_counter();new=new.refresh();fast=perf_counter()-t
        assert old.generation==new.generation and old.blocks==new.blocks
        result[phase]=dict(baseline_s=baseline,fast_s=fast,generation=new.generation,alloc=alloc(new),score=assess(new,flat(b,probes),probes),cache=new.planning_accounting())
    return dict(seed=seed,regime=regime,objective=objective,budget=budget,results=result)

if __name__=='__main__':
    # Both explicit objectives on three prior-world seeds are exact replay,
    # not independent samples; stress panel uses fresh seeds.
    output=[];p=Path(__file__).with_name('fast_budget_replay_results.json')
    for regime in ('sparse_skew','mixed'):
        for seed in SEEDS:
            for objective in ('latency','memory'):
                r=run(seed,regime,objective);output.append(r);p.write_text(json.dumps(output,indent=2)+'\n')
                print(regime,seed,objective,[(k,round(v['baseline_s'],3),round(v['fast_s'],3),v['generation'][:12]) for k,v in r['results'].items()],flush=True)
