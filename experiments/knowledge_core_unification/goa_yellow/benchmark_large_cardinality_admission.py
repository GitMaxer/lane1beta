"""Fresh public-reachable bounded direct seed panel, exact current HKB."""
from collections import Counter
from itertools import combinations
import random,json
from pathlib import Path
from .cognitive_menu import dispatch,LargeCardinalityIntent,CardinalityIntent,GraphIntent
from .hkb_direct import bind_hkb_read
from .test_grouped_fact_masks import load_actual

FAMILIES=('cycle_typed','functional_pair','multi_source','mixed','source_rich','single_subject')
SEEDS=(441071,441083);SIZES=(128,512,1024,2048,4096);FACTORS=(100,300,10000)

def fixture(h,Request,n,f,seed):
    rng=random.Random(seed*17+n)
    entities={'a':'T','b':'U','c':'V','d':'T','e':'T','x':'T','z':'T','empty':'T'}
    roles=(h.Role('f','T','T',True),h.Role('r','T','T',False),h.Role('tu','T','U',False),h.Role('uv','U','V',False),h.Role('vt','V','T',False))
    ps={
      'cycle_typed':(('a','tu','b','s'),('b','uv','c','s'),('c','vt','a','s'),('a','r','x','t')),
      'functional_pair':(('a','f','d','s'),('a','f','e','s'),('a','r','d','s'),('d','r','x','s'),('d','f','z','s'),('a','r','z','s')),
      'multi_source':(('a','f','d','s'),('a','f','d','t'),('a','f','d','u'),('a','f','e','s'),('a','f','e','t'),('a','r','z','s')),
      'mixed':(('a','f','d','s'),('a','f','e','s'),('a','r','d','s'),('d','r','e','s'),('e','r','a','s'),('a','f','d','t'),('d','f','a','t'),('x','r','z','u'),('a','r','z','s')),
      'single_subject':(('a','f','d','s'),('a','f','e','s'),('a','r','d','s'),('a','r','e','s'),('a','r','x','s'),('a','tu','b','s'))}
    if f=='source_rich':spec=[('a','f',rng.choice(('d','d','e')),f'src{i:05d}') for i in range(n)]
    else:spec=[rng.choice(ps[f]) for _ in range(n)]
    obs=tuple(h.Fact(f'k{i:05d}','C',a,p,b,s) for i,(a,p,b,s) in enumerate(spec));w=h.Map(entities,roles,obs)
    req=Request('owner',w.version,'C',tuple(r.name for r in roles),1,subjects=tuple(sorted({a for a,p,b,s in spec})),expected_scope_version=w.scope_versions['C'])
    assert len(req.subjects)<=8 and len(req.roles)<=16
    return w,req,spec

def oracle(w,spec,f,classify):
    if f=='source_rich':return max(Counter((a,p,b) for a,p,b,s in spec).values())
    # Independent exhaustive weighted subset of actual classifier on one
    # representative for each identical (source, proposition) group.
    weights=Counter(spec);representatives={}
    for i,x in enumerate(spec):representatives.setdefault(x,f'k{i:05d}')
    keys=tuple(representatives.values());q=classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=keys,budget=len(keys)+len(keys)*(len(keys)-1)//2)
    allowed={frozenset(x) for x in q.compatible};weighted={k:weights[p] for p,k in representatives.items()}
    return max(sum(weighted[k] for k in ks) for r in range(len(keys)+1) for ks in combinations(keys,r) if all(frozenset(pair) in allowed for pair in combinations(ks,2)))

def validate(r,w,req,n,truth,mode):
    assert r.charged<=r.effective_budget and not r.execution_permitted
    assert (r.owner,r.generation,r.context)==(req.owner,req.generation,req.context)
    if mode=='large':
        if r.independently_certified:
            out=r.result;assert out.independently_optimal and out.cardinality==truth and out.upper_bound==truth
            assert r.query_view.complete and len(r.query_view.edges)==n and r.view_digest==r.query_view.view_digest
            assert r.pair_evidence is None and r.work.graph_build_work==r.work.record_pair==0
            assert r.query_view.seeds and tuple(x.subject for x in r.query_view.seeds)==req.subjects
            assert r.query_view.roles==req.roles and r.query_view.scope_version==req.expected_scope_version
            assert out.scope_version==req.expected_scope_version and r.charged==r.work.extraction+out.work+32+2*(len(req.roles)+len(req.subjects))
        else:assert r.result is None and r.query_view is None and r.view_digest is None
    elif r.independently_certified:
        if mode=='legacy':assert r.result.cardinality==truth
        else:assert len(r.result.search.witness)==truth

def main():
    h,classify,Request,B,e,v=load_actual();binding=bind_hkb_read(h.read);rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for f in FAMILIES:
                w,req,spec=fixture(h,Request,n,f,seed);truth=oracle(w,spec,f,classify)
                for factor in FACTORS:
                    cap=n*factor
                    for mode in ('large','legacy','view_selected_root','grouped_root'):
                        if mode=='large':intent=LargeCardinalityIntent(req,n);build='exact'
                        elif mode=='legacy':intent=CardinalityIntent(req);build='exact'
                        else:intent=GraphIntent(req,solver='independent_certificate');build=mode.removesuffix('_root')
                        r=dispatch(w,intent,budget=cap,hkb_binding=binding,build_mode=build);validate(r,w,req,n,truth,mode)
                        if factor>=300 and mode=='large':assert r.independently_certified,(seed,n,f,mode,r.reason)
                        if factor==10000 and mode=='legacy' and n<=512:assert r.independently_certified
                        if n>512 and mode!='large':assert not r.independently_certified
                        result=r.result;count=None
                        if result is not None:count=result.cardinality if mode in ('large','legacy') else len(result.search.witness)
                        rows.append(dict(seed=seed,n=n,family=f,factor=factor,mode=mode,cert=r.independently_certified,truth=truth,count=count,work=r.charged,status=r.status,reason=r.reason,ledger=vars(r.work) if r.work else None))
                print(seed,n,f,truth,flush=True)
    Path(__file__).with_name('LARGE_CARDINALITY_ADMISSION_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
