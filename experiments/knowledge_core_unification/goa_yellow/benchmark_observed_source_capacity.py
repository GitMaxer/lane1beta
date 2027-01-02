"""Fresh maximum distinct-label capacity comparison and original author transfer."""
import argparse,itertools,json,random
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_distinct_sources import DistinctSourceIntent,qualify_distinct_sources
from .observed_source_capacity import qualify_source_capacity
from .test_observed_source_capacity import capacity_oracle,check
from .benchmark_observed_distinct_sources_random import make
from .benchmark_observed_distinct_sources import explicit,CAPS
from .benchmark_u16_context_transfer import load_reference
METHODS=('kuhn','kuhn_free_first','hopcroft_karp','subset_dp')

def deficient(c,seed,n,regime):
    rng=random.Random(seed);d=min(n+1,6);names=tuple(f'x{j}' for j in range(d));entities={x:'N' for x in names}
    roles=tuple(c.Role(f'r{j}','N','N',True) for j in range(n));facts=[];atoms=[]
    # Distinct known label pools, with several deficient atoms in each block.
    split=n//2;pool_a=tuple(f'g{x}' for x in rng.sample(range(100,160),1 if split<3 else split-2))
    pool_b=tuple(f'g{x}' for x in rng.sample(range(200,260),1 if n-split<3 else n-split-2))
    for j in range(n):
        l,r=j%d,(j+1)%d;atoms.append(PatternAtom(f'v{l}',f'r{j}',f'v{r}'))
        pool=(pool_a if j<split else pool_b) if regime=='disjoint_deficits' else pool_a
        for k,g in enumerate(pool):
            for h in range(1+rng.randrange(3)):
                facts.append(c.Fact(f'f{j}-{k}-{h}','scope',names[l],f'r{j}',names[r],g))
    w=c.Map(entities,roles,tuple(facts));vs=tuple(PatternVariable(f'v{j}','N',(name,)) for j,name in enumerate(names))
    return w,DistinctSourceIntent(PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,tuple(atoms)),names)

def run(a):
    rows=[];stats=Counter();versions=set();external_versions=set();c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    def process(w,q,fold,regime,b):
        capacity,groups=capacity_oracle(w,q);n=len(groups)
        stats[fold+'_unqualified' if capacity is None else fold+'_full' if capacity==n else fold+'_partial']+=1
        stats['actual_atom_slots']+=n;stats['actual_source_groups']+=sum(len(s) for s in groups)
        stats['actual_capacity_sum']+=capacity or 0
        if capacity is not None:
            stats['actual_shortage_sum']+=n-capacity
            base=qualify_distinct_sources(b,w,q,budget=CAPS[-1],method='augment')
            assert base.qualified
            if capacity<n:
                first=len(base.deficit.atoms)-len(base.deficit.source_groups)
                assert first<=n-capacity
                stats['first_hall_strict_lower']+=int(first<n-capacity)
                stats['first_hall_deficit_sum']+=first
                stats['full_capacity_deficit_sum']+=n-capacity
            if n<=4:
                brute=max(sum(g is not None for g in t) for t in itertools.product(*((None,)+tuple(s) for s in groups)) if len({g for g in t if g is not None})==sum(g is not None for g in t))
                assert capacity==brute;stats['small_brute_partial']+=1
        for cap in CAPS:
            for method in METHODS:
                r=qualify_source_capacity(b,w,q,budget=cap,method=method)
                check(w,q,r,cap)
                if r.qualified:
                    stats['qualified_checks']+=1;stats['matched_checks']+=len(r.matched);stats['cover_checks']+=int(r.cover is not None)
                rows.append(dict(fold=fold,regime=regime,atoms=n,capacity=capacity,cap=cap,method=method,complete=int(r.qualified),work=r.work_units,join=r.cost.join,index=r.cost.index,witness=r.cost.witness))
    for fold in ('CAL','HELD'):
        for family,regime in enumerate(('dense_hall','sparse_hall','guaranteed','dense_guaranteed','random','filtered','missing','conflict','strict','disjoint_deficits','common_pool')):
            for j in range(12):
                seed=13025000+family*100+j+(90000 if fold=='HELD' else 0)
                w,q=deficient(c,seed,4+j%5,regime) if regime in ('disjoint_deficits','common_pool') else make(c,seed,2+j%7,regime)
                versions.add(w.version);process(w,q,fold,regime,binding)
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins);binding=bind_hkb_read(core.read)
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);w=split.visible;external_versions.add(w.version)
            for ctx in (tuple(split.vocab)[0],tuple(split.vocab)[2]):
                domain=split.vocab[ctx]
                for x in domain[:4]:
                    for typ,path in (('author_distinct',('a','b','d')),('author_repeat',('a','b','a')),('author_head',('a','b','h'))):
                        names=[x]
                        for r in path:
                            f=w.lookup(ctx,names[-1],r);names.append(f[0].obj if f else domain[0])
                        q=explicit(w,ctx,tuple(names),tuple((j,r,j+1) for j,r in enumerate(path)),(domain,)*4)
                        process(w,q,'EXTERNAL',typ,binding)
    maps={tests.W.version:tests.W};orig=tests.read
    def capture(w,*args,**kwargs):maps[w.version]=w;return orig(w,*args,**kwargs)
    for name in ('test_source_regression','test_multiple_independent_witnesses','test_missing_path','test_conflicting_head_and_premise','test_set_paths_and_budget','test_two_laws'):
        with patch.object(tests,'read',capture):getattr(tests.ScopeTests(name),name)()
    roles=(tests.RULE.path[0],tests.RULE.path[1],tests.RULE.head)
    for w in maps.values():
        external_versions.add(w.version)
        for ctx in ('А','Б','В'):
            x='конь';p=w.lookup(ctx,x,roles[0]);y=p[0].obj if p else 'монета';p=w.lookup(ctx,y,roles[1]);z=p[0].obj if p else 'дерево'
            names=(x,y,z);domains=tuple(tuple(s for s,k in w.entities.items() if k==w.entities[x]) for x in names)
            q=explicit(w,ctx,names,((0,roles[0],1),(1,roles[1],2),(0,roles[2],2)),domains);process(w,q,'CHESS','authored_chess',binding)
    summaries=[];paired=[]
    for fold in ('CAL','HELD','EXTERNAL','CHESS'):
        for fam in ('ALL',*sorted({r['regime'] for r in rows if r['fold']==fold})):
            for cap in CAPS:
                for method in METHODS:
                    sample=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==method and (fam=='ALL' or fam==r['regime'])]
                    good=[r for r in sample if r['complete']]
                    summaries.append(dict(fold=fold,regime=fam,cap=cap,method=method,n=len(sample),complete=len(good),work=median(r['work'] for r in good) if good else None,join=median(r['join'] for r in good) if good else None))
            aa=[r for r in rows if r['fold']==fold and r['cap']==CAPS[-1] and r['method']=='kuhn' and (fam=='ALL' or fam==r['regime'])]
            for method in METHODS[1:]:
                bb=[r for r in rows if r['fold']==fold and r['cap']==CAPS[-1] and r['method']==method and (fam=='ALL' or fam==r['regime'])]
                common=[(x,y) for x,y in zip(aa,bb) if x['complete'] and y['complete']]
                paired.append(dict(fold=fold,regime=fam,control=method,common=len(common),kuhn_lower=sum(x['work']<y['work'] for x,y in common),ratio=median(x['work']/y['work'] for x,y in common) if common else None))
    result=dict(core_sha=PINNED_CORE_SHA256,actual_maps=len(versions),authored_actual_maps=len(external_versions),authored_pins=pins,trials=len(rows),wrong=0,**stats,summary=summaries,paired=paired)
    Path(a.json).write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ('summary','paired')})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('hkb-core','reference','pins','json'):p.add_argument('--'+k,required=True)
    run(p.parse_args())
