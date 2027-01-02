"""Fresh independently randomized source-incidence transfer with 2–8 actual atoms."""
import argparse,json,random,itertools
from collections import Counter
from statistics import median
from pathlib import Path
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_distinct_sources import DistinctSourceIntent,qualify_distinct_sources
from .test_observed_distinct_sources import oracle,check
from .benchmark_observed_distinct_sources import METHODS,CAPS

def make(c,seed,n,regime):
    rng=random.Random(seed);d=min(n+1,6);names=tuple(f'x{j}' for j in range(d));entities={x:'N' for x in names};entities['other']='N'
    roles=tuple(c.Role(f'r{j}','N','N',regime in ('conflict','functional')) for j in range(n));facts=[]
    topo=[j%d for j in range(n+1)]
    # Set of unique labels names and canonical order shuffled per actual graph.
    size=rng.randint(n+1,n+10);all_groups=[f'g{k}' for k in rng.sample(range(100,300),size)]
    permutation=rng.sample(all_groups,n)
    deficient=rng.randint(2,n) if n>1 else 2
    selected=set(rng.sample(range(n),deficient))
    hall_pool=rng.sample(all_groups,deficient-1)
    atoms=[]
    for j in range(n):
        if regime=='missing' and j==n-1:
            groups=[]
        elif regime=='dense_hall':groups=hall_pool if j in selected else all_groups
        elif regime=='sparse_hall':
            pool=hall_pool if j in selected else all_groups
            groups=rng.sample(pool,rng.randint(1,min(3,len(pool))))
        elif regime=='guaranteed':
            groups=list(set([permutation[j]]+rng.sample(all_groups,rng.randrange(0,min(size,4)))))
        elif regime=='dense_guaranteed':
            groups=list(set([permutation[j]]+rng.sample(all_groups,rng.randint(3,size))))
        else:groups=rng.sample(all_groups,rng.randint(1,min(size,5)))
        if regime=='filtered' and groups:
            filt=groups[0] if j%2==0 else None
        else:filt=None
        l,r=topo[j],topo[j+1];atoms.append(PatternAtom(f'v{l}',roles[j].name,f'v{r}',filt))
        for k,g in enumerate(sorted(groups)):
            for h in range(1+rng.randrange(0,3)):
                facts.append(c.Fact(f'f{j}-{k}-{h}','scope',names[l],roles[j].name,names[r],g))
        if regime in ('conflict','strict') and j==n-1:facts.append(c.Fact('clash','scope',names[l],roles[j].name,'other','outside'))
    facts.append(c.Fact('foreign','foreign',names[0],roles[0].name,names[1],'foreign-g'))
    w=c.Map(entities,roles,tuple(facts));vs=tuple(PatternVariable(f'v{j}','N',(name,'other')) for j,name in enumerate(names))
    q=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,tuple(atoms),regime=='strict')
    return w,DistinctSourceIntent(q,names)

def run(a):
    c=load_core(a.hkb_core);b=bind_hkb_read(c.read);versions=set();rows=[];counts=Counter()
    for cohort in ('CAL','HELD'):
        for family,regime in enumerate(('dense_hall','sparse_hall','guaranteed','dense_guaranteed','random','filtered','missing','conflict','strict')):
            for j in range(12):
                n=2+j%7
                w,q=make(c,12991000+family*100+j+(90000 if cohort=='HELD' else 0),n,regime)
                versions.add(w.version);status,groups=oracle(w,q);counts[cohort+'_'+status]+=1
                counts['actual_atom_slots']+=len(groups);counts['actual_groups']+=sum(len(s) for s in groups)
                if n<=4:
                    brute=all(groups) and any(len(set(t))==len(t) for t in itertools.product(*(tuple(s) for s in groups)))
                    assert brute==(status=='distinct_labels');counts['small_product']+=1
                if regime in ('dense_hall','sparse_hall'):assert status=='insufficient_distinct_labels'
                if regime in ('guaranteed','dense_guaranteed'):assert status=='distinct_labels'
                for cap in CAPS:
                    for m in METHODS:
                        r=qualify_distinct_sources(b,w,q,budget=cap,method=m);check(w,q,r,cap)
                        if r.qualified:counts['qualified']+=1;counts['choices']+=len(r.choices);counts['hall']+=int(r.deficit is not None)
                        rows.append(dict(cohort=cohort,regime=regime,case=j,status=status,cap=cap,method=m,complete=int(r.qualified),work=r.work_units,join=r.cost.join))
    sums=[];paired=[]
    for cohort in ('CAL','HELD'):
        for fam in ('ALL',*sorted({r['regime'] for r in rows})):
            for cap in CAPS:
                for m in METHODS:
                    sample=[r for r in rows if r['cohort']==cohort and r['cap']==cap and r['method']==m and (fam=='ALL' or fam==r['regime'])]
                    good=[r for r in sample if r['complete']]
                    sums.append(dict(cohort=cohort,regime=fam,cap=cap,method=m,n=len(sample),complete=len(good),work=median(r['work'] for r in good) if good else None,join=median(r['join'] for r in good) if good else None))
            aa=[r for r in rows if r['cohort']==cohort and r['cap']==CAPS[-1] and r['method']=='augment' and (fam=='ALL' or fam==r['regime'])]
            for m in METHODS[1:]:
                bb=[r for r in rows if r['cohort']==cohort and r['cap']==CAPS[-1] and r['method']==m and (fam=='ALL' or fam==r['regime'])]
                common=[(x,y) for x,y in zip(aa,bb) if x['complete'] and y['complete']]
                paired.append(dict(cohort=cohort,regime=fam,control=m,common=len(common),augment_lower=sum(x['work']<y['work'] for x,y in common),ratio=median(x['work']/y['work'] for x,y in common) if common else None))
    result=dict(core_sha=PINNED_CORE_SHA256,actual_maps=len(versions),trials=len(rows),wrong=0,**counts,summary=sums,paired=paired)
    Path(a.json).write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ('summary','paired')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--json',required=True);run(p.parse_args())
