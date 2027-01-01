"""Skew/mixed-mask allocation benchmark; cold budget chosen without future data."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .affine_capacity import AffineMemory
from .body import KnowledgeBody
from .bound_world import record
from .superposition import Memory
from .hybrid_pages import HybridMemory
from .hybrid_benchmark import key,flat,assess,FlatMemory,pages
from .budget_pages import BudgetMemory,_geometry

SEEDS=(19121,19139,19157)
N=28

def make(seed,regime):
    rng=np.random.default_rng(seed);states={};places={};receipts={}
    ids=[f'datum-{i:02}' for i in range(N)]
    b=KnowledgeBody('budget-panel-'+regime,ids+['new-small','new-wide','sensor'],{'sense':('agent','patient')},deep_limit=4096)
    for i,who in enumerate(ids):
        if regime=='sparse_skew':
            width=[1,2,2,3,4,6,8][i%7]
            ctx='dense' if i<17 else f'rare-{i}'
        else:
            width=[1,2,4,7,12,18,24,32,48,64][i%10]
            ctx='dense' if i<17 else 'sparse-'+str(i%5)
        scope='lab' if i<22 else 'archive'
        place=(scope,ctx,7);places[who]=place
        indices=rng.choice(64,width,replace=False)
        state={int(j):tuple(map(float,rng.dirichlet(np.ones(3)))) for j in indices}
        states[who]=state;receipts[who]=record(b,'obs-'+who,who,state,place=place)
    return b,states,places,receipts

def alloc(m):
    a=m.allocation();a['total']=sum(a[k] for k in ('payload','directory','generation_and_epoch'))
    return a

def run(seed,regime):
    b,states,places,receipts=make(seed,regime)
    probes=[key(who,places[who]) for who in states]
    places['new-small']=('lab','rare-new',7);places['new-wide']=('archive','new',7)
    probes += [key(who,places[who]) for who in ('new-small','new-wide')]
    probes.append(key('datum-00',('lab','wrong',7)))
    expected=flat(b,probes)
    configs={}
    for width in (256,512):
        configs.update({f'stock{width}':lambda width=width: Memory.acquire(b,('sense',),width=width,seed=seed),f'hybrid{width}':lambda width=width: HybridMemory.acquire(b,('sense',),width=width,seed=seed,load_fraction=.90),f'affine{width}':lambda width=width: AffineMemory.acquire(b,('sense',),width=width,seed=seed,mode='dense')})
    models={};results={}
    for name,create in configs.items():
        t=perf_counter()
        try:m=create()
        except ValueError as e:results[name]={'refused':str(e)};continue
        elapsed=perf_counter()-t;models[name]=m
        results[name]={'initial_alloc':alloc(m),'build_ms':elapsed*1e3,'initial':assess(m,expected,probes)}
    # Budget derived exclusively from baseline cold footprint, never added or edited content.
    tight=min(results[n]['initial_alloc']['total'] for n in ('stock256','stock512') if 'initial_alloc' in results[n]);loose=tight+4096
    fc=FlatMemory(b,probes);results['flat']={'initial_alloc':alloc(fc),'initial':assess(fc,expected,probes)}
    for name,budget,objective in [('budget_tight',tight,'latency'),('budget_slack',loose,'latency'),('budget_compact',tight,'memory')]:
        _geometry.cache_clear();t=perf_counter()
        try:m=BudgetMemory.acquire(b,('sense',),budget=budget,seed=seed,optimize=objective)
        except ValueError as e:results[name]={'refused':str(e),'budget':budget};continue
        elapsed=perf_counter()-t;models[name]=m
        results[name]={'initial_alloc':alloc(m),'build_ms':elapsed*1e3,'initial':assess(m,expected,probes),'geometry_cache':_geometry.cache_info()._asdict()}
    # One real correction and two new context insertions; no reselecting budget.
    change='datum-02';state={j:tuple(reversed(p)) for j,p in states[change].items()}
    record(b,'obs-'+change,change,state,revision=1,place=places[change])
    record(b,'obs-new-small','new-small',{9:(.2,.3,.5),13:(0,1,0)},place=places['new-small'])
    record(b,'obs-new-wide','new-wide',{j:(.2,.3,.5) for j in range(24 if regime=='mixed' else 6)},place=places['new-wide'])
    expected2=flat(b,probes);fc=FlatMemory(b,probes);results['flat'].update(update_alloc=alloc(fc),updated=assess(fc,expected2,probes))
    successful={}
    for name,m in models.items():
        t=perf_counter()
        try:n=m.refresh()
        except ValueError as e:results[name]['update_refused']=str(e);continue
        results[name].update(update_alloc=alloc(n),update_ms=(perf_counter()-t)*1e3,updated=assess(n,expected2,probes),reused=sum(any(p is q for q in pages(m)) for p in pages(n)))
        successful[name]=n
    for receipt in receipts['datum-03']:b.revoke(receipt)
    expected3=flat(b,probes);fc=FlatMemory(b,probes);results['flat'].update(revoked_alloc=alloc(fc),revoked=assess(fc,expected3,probes))
    for name,m in successful.items():
        try:n=m.refresh()
        except ValueError as e:results[name]['revoke_refused']=str(e);continue
        results[name].update(revoked_alloc=alloc(n),revoked=assess(n,expected3,probes))
    return dict(seed=seed,regime=regime,tight=tight,slack=loose,results=results)


def main():
    target=Path(__file__).with_name('budget_pages_results.json');output=[]
    for regime in ('sparse_skew','mixed'):
        for seed in SEEDS:
            r=run(seed,regime);output.append(r);target.write_text(json.dumps(output,indent=2)+'\n')
            print(regime,seed,'budget',r['tight'],[(k,v.get('initial_alloc',{}).get('total'),v.get('updated',{}).get('correct',v.get('update_refused','-'))) for k,v in r['results'].items()],flush=True)

if __name__=='__main__':main()
