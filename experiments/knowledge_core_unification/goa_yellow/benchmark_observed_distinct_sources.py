"""Fresh actual finite observed source matching comparison."""
import argparse,itertools,json
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_distinct_sources import DistinctSourceIntent,qualify_distinct_sources
from .test_observed_distinct_sources import fixture,oracle,check
from .benchmark_u16_context_transfer import load_reference

METHODS=('augment','augment_free_first','stream','hall_then_augment')
REGIMES=('rich','hall','subset_hall','augment','filtered','random','missing','conflict','strict')
CAPS=(512,1024,2048,4096,8192,32768,131072)
def explicit(w,scope,names,atoms,domains):
    vs=tuple(PatternVariable(f'v{j}',w.entities[x],tuple(domains[j])) for j,x in enumerate(names))
    q=PatternIntent('caller',w.version,scope,w.scope_versions[scope],vs,tuple(PatternAtom(f'v{l}',role,f'v{r}') for l,role,r in atoms))
    return DistinctSourceIntent(q,names)

def run(a):
    rows=[];stats=Counter();versions=set();external_versions=set();c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    def process(w,q,fold,regime,b):
        status,groups=oracle(w,q);stats[fold+'_'+status]+=1;stats['actual_atom_slots']+=len(groups);stats['actual_groups']+=sum(len(s) for s in groups)
        stats['actual_eligible_refs']+=sum(len(ids) for g in groups for ids in g.values());stats['multi_source_atoms']+=sum(len(g)>1 for g in groups)
        if len(groups)<=3:
            brute=all(groups) and any(len(set(t))==len(t) for t in itertools.product(*(tuple(s) for s in groups)))
            assert brute==(status=='distinct_labels');stats['small_cartesian_crosscheck']+=1
        for cap in CAPS:
            for method in METHODS:
                r=qualify_distinct_sources(b,w,q,budget=cap,method=method)
                check(w,q,r,cap)
                if r.qualified:
                    stats['qualified_checks']+=1;stats['choices_checked']+=len(r.choices);stats['hall_checked']+=int(r.deficit is not None)
                rows.append(dict(fold=fold,regime=regime,atoms=len(groups),status=status,cap=cap,method=method,complete=int(r.qualified),work=r.work_units,join=r.cost.join,index=r.cost.index,extraction=r.cost.extraction,verification=r.cost.verification,witness=r.cost.witness))
    for fold in ('CAL','HELD'):
        for n in (2,3,5,8):
            for j,regime in enumerate(REGIMES):
                w,q=fixture(c,12982000+100*n+j+(90000 if fold=='HELD' else 0),n,regime);versions.add(w.version);process(w,q,fold,regime,binding)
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
            print('authored',size,seed,flush=True)
    # Original chess variants captured without modifying test declarations.
    maps={tests.W.version:tests.W}
    original=tests.read
    def capture(w,*args,**kwargs):maps[w.version]=w;return original(w,*args,**kwargs)
    for name in ('test_source_regression','test_multiple_independent_witnesses','test_missing_path','test_conflicting_head_and_premise','test_set_paths_and_budget','test_two_laws'):
        with patch.object(tests,'read',capture):getattr(tests.ScopeTests(name),name)()
    roles=(tests.RULE.path[0],tests.RULE.path[1],tests.RULE.head)
    for w in maps.values():
        external_versions.add(w.version)
        for ctx in ('А','Б','В'):
            x='конь';p=w.lookup(ctx,x,roles[0]);y=p[0].obj if p else 'монета';p=w.lookup(ctx,y,roles[1]);z=p[0].obj if p else 'дерево'
            names=(x,y,z);domains=tuple(tuple(s for s,k in w.entities.items() if k==w.entities[x]) for x in names)
            q=explicit(w,ctx,names,((0,roles[0],1),(1,roles[1],2),(0,roles[2],2)),domains);process(w,q,'CHESS','authored_chess',binding)
    summaries=[]
    for fold in ('CAL','HELD','EXTERNAL','CHESS'):
        categories=('ALL',)+tuple(sorted({r['regime'] for r in rows if r['fold']==fold}))
        for regime in categories:
            for cap in CAPS:
                for method in METHODS:
                    sample=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==method and (regime=='ALL' or regime==r['regime'])]
                    complete=[r for r in sample if r['complete']]
                    if sample:summaries.append(dict(fold=fold,regime=regime,cap=cap,method=method,attempts=len(sample),complete=len(complete),median_work=median(r['work'] for r in complete) if complete else None,median_join=median(r['join'] for r in complete) if complete else None,status=dict(Counter(r['status'] for r in complete))))
    out=dict(core_sha=PINNED_CORE_SHA256,generated_actual_maps=len(versions),authored_actual_maps=len(external_versions),authored_pins=pins,trials=len(rows),wrong=0,**stats,summary=summaries)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='summary'})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('hkb-core','reference','pins','json'):p.add_argument('--'+k,required=True)
    run(p.parse_args())
