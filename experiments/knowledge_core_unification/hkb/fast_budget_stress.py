"""CPU source-backed stress plus condition-planner equivalence, 100–1000 records."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import json,sys,resource
import numpy as np
from .body import KnowledgeBody
from .bound_world import record
from .superposition import Memory,values,_probe
from .joint import factual
from .budget_pages import BudgetMemory,_geometry
from .fast_budget_pages import FastBudgetMemory
from .budget_pages_benchmark import alloc
from .hybrid_benchmark import key,flat,assess


def make(seed,n):
    rng=np.random.default_rng(seed);ids=[f'node-{i:04}' for i in range(n)]
    b=KnowledgeBody('fast-budget-stress',ids+['new-node','sensor'],{'sense':('agent','patient')},deep_limit=4096)
    states={};places={};receipts={};dominant=min(n//2,72)
    for i,who in enumerate(ids):
        if i<dominant:
            count=[1,2,3,4,6,8][i%6];scope='dominant';context='hub' if i<dominant*3//4 else f'rare-{i}'
        else:
            # Dense mixed-mask stress, dozens of independent update domains.
            count=[2,5,12,24,32,48,64][i%7];scope=f'group-{(i-dominant)//24:03}';context=f'ctx-{i%5}'
        place=(scope,context,7);places[who]=place
        state={int(j):tuple(map(float,rng.dirichlet(np.ones(3)))) for j in rng.choice(64,count,replace=False)}
        states[who]=state;receipts[who]=record(b,'obs-'+who,who,state,place=place)
    return b,states,places,receipts,dominant


def verify(m,expected):
    # Verify every admitted source value from decoded pages once, not repeated
    # per-record decode; sampled actual recover calls exercise entry point.
    checked=0;maximum=0.;keys=set()
    for page in m.blocks:
        decoded=page.unbind(m.seed);assert decoded is not None
        for k,f in decoded.items():
            assert k in expected and f.mask==expected[k].mask and k not in keys
            error=float(np.max(abs(values(f)-values(expected[k]))));maximum=max(maximum,error);assert error<1e-8
            checked+=1;keys.add(k)
    assert keys==set(expected)
    return {'correct':checked,'max_abs_error':maximum}


def run(n,seed,method):
    # Every method runs independently in a fresh process against identical
    # seeded source corpus and the same cold stock-derived budget.
    t=perf_counter();b,states,places,receipts,dominant=make(seed,n);source_build=perf_counter()-t
    keys=[key(who,places[who]) for who in states];newplace=('dominant','new-context',7)
    probes=keys+[key('new-node',newplace),key('node-0000',('dominant','wrong',7))]
    budget=min(alloc(Memory.acquire(b,('sense',),width=w,seed=seed))['total'] for w in (256,512))+4096
    _geometry.cache_clear();cls=BudgetMemory if method=='stockplanner' else FastBudgetMemory
    t=perf_counter();m=cls.acquire(b,('sense',),budget=budget,seed=seed);cold=perf_counter()-t
    initial=verify(m,flat(b,probes));sample=list(dict.fromkeys(probes[::max(1,n//40)]+probes[-2:]+[keys[3]]))
    snapshot={'generation':m.generation,'alloc':alloc(m),'verify':initial,'sample_recover':assess(m,flat(b,probes),sample),'seconds':cold}
    if method=='fast':snapshot['cache']=m.planning_accounting()
    else:snapshot['cache']=_geometry.cache_info()._asdict()
    # One genuine same-mask correction, then actual insertion in dominant
    # bucket. Warm planner cannot learn from held values: only structure changes.
    who='node-0002';rotated={j:(p[1],p[2],p[0]) for j,p in states[who].items()}
    record(b,'obs-'+who,who,rotated,revision=1,place=places[who]);assert m.recover(keys[2])[0]=='stale'
    t=perf_counter();old=m;m=m.refresh();revision=perf_counter()-t
    rev={'generation':m.generation,'alloc':alloc(m),'verify':verify(m,flat(b,probes)),'seconds':revision,'reuse':sum(any(p is q for q in old.blocks) for p in m.blocks)}
    if method=='fast':rev['cache']=m.planning_accounting()
    record(b,'obs-new','new-node',{j:(.2,.3,.5) for j in range(7)},place=newplace)
    t=perf_counter();old=m;m=m.refresh();growth=perf_counter()-t
    grow={'generation':m.generation,'alloc':alloc(m),'verify':verify(m,flat(b,probes)),'sample_recover':assess(m,flat(b,probes),sample),'seconds':growth,'reuse':sum(any(p is q for q in old.blocks) for p in m.blocks)}
    if method=='fast':grow['cache']=m.planning_accounting()
    for r in receipts['node-0003']:b.revoke(r)
    t=perf_counter();old=m;m=m.refresh();revocation=perf_counter()-t
    revoke={'generation':m.generation,'alloc':alloc(m),'verify':verify(m,flat(b,probes)),'sample_recover':assess(m,flat(b,probes),sample),'seconds':revocation,'reuse':sum(any(p is q for q in old.blocks) for p in m.blocks)}
    assert m.recover(keys[3])[0]=='missing'
    revoke['revoked_direct_status']='missing'
    if method=='fast':revoke['cache']=m.planning_accounting()
    result=dict(n=n,seed=seed,dominant=dominant,method=method,budget=budget,source_build_seconds=source_build,process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,initial=snapshot,revision=rev,growth=grow,revocation=revoke)
    return result

if __name__=='__main__':
    n=int(sys.argv[1]);seed=int(sys.argv[2]);method=sys.argv[3]
    result=run(n,seed,method)
    target=Path(__file__).with_name(f'fast_stress_{n}_{seed}_{method}.json');target.write_text(json.dumps(result,indent=2)+'\n')
    print(n,seed,method,[(p,result[p]['seconds'],result[p]['alloc']['total'],result[p]['generation'][:12]) for p in ('initial','revision','growth','revocation')],result['process_maxrss_kib'],flush=True)
