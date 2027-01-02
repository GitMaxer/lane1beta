import json,random,hashlib
from pathlib import Path
from itertools import combinations
try:
    from .operators import CompatibilityGraph,max_clique
    from .hybrid_clique import hybrid_max_clique
    from .root_certificate import root_certificate_max_clique
    from .budget_audit import audit_search_result,audit_hybrid_result,audit_root_certificate,worst_case_audit_reserve
    from .anytime_cover import audited_cover
    from .test_grouped_fact_masks import load_actual
    from .constructor_selector import build_selected_from_explicit_pairs
except ImportError:
    from operators import CompatibilityGraph,max_clique
    from hybrid_clique import hybrid_max_clique
    from root_certificate import root_certificate_max_clique
    from budget_audit import audit_search_result,audit_hybrid_result,audit_root_certificate,worst_case_audit_reserve
    from anytime_cover import audited_cover
    from test_grouped_fact_masks import load_actual
    from constructor_selector import build_selected_from_explicit_pairs
HERE=Path(__file__).parent
LOCK='79c4929affbdcbe168360a1a0cd8f275fa11d56169161fbd264f9a0e86e85ce0'
FAMILIES=('sparse','dense','disjoint','multipartite','near_multipartite','planted','empty','complete')
def fixture(n,f,seed):
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    ids=list(map(str,range(n)));rng.shuffle(ids)
    def edge(i,j):
        if f=='sparse':return rng.random()<.08
        if f=='dense':return rng.random()<.72
        if f=='disjoint':return i//(n//4)==j//(n//4)
        if f=='multipartite':return i//4!=j//4
        if f=='near_multipartite':return rng.random()<(.04 if i//4==j//4 else .9)
        if f=='planted':return j<n//4 or rng.random()<.12
        return f=='complete'
    e=[(ids[i],ids[j]) for i,j in combinations(range(n),2) if edge(i,j)]
    return CompatibilityGraph.from_edges(ids,e)
def methods(g,b):
    r=audited_cover(g,b)
    yield 'cover',(r.ok,r.audit.lower,r.audit.upper,r.work,False)
    for k in ('clique','hybrid','root_certificate'):
        for optimistic in (False,True):
            # Optimistic uses whole cap then only remaining work for audit.
            reserve=0 if optimistic else worst_case_audit_reserve(g.size,k)
            name=k+('_optimistic' if optimistic else '')
            if reserve>b:
                yield name,(False,None,None,0,False);continue
            cap=b-reserve
            if k=='clique':
                s=max_clique(g,cap);a=audit_search_result(g,s,operator='max_clique_color',solver_budget=cap,audit_budget=b-s.work);u=g.size
            elif k=='hybrid':
                r=hybrid_max_clique(g,cap,policy='always_color');s=r.search;a=audit_hybrid_result(g,r,solver_budget=cap,audit_budget=b-s.work);u=g.size
            else:
                r=root_certificate_max_clique(g,cap);s=r.search;a=audit_root_certificate(g,r,solver_budget=cap,audit_budget=b-s.work);u=r.independent_upper
            yield name,(a.ok,len(s.witness) if a.ok else None,u if a.ok else None,s.work+a.work,s.complete and a.ok)
def actual(h,oracle,n,f,seed):
    rng=random.Random(seed+n)
    entities={f'a{i}':'T' for i in range(n+1)}
    roles=(h.Role('r','T','T',False),h.Role('f','T','T',True));obs=[]
    for i in range(n):
        if f=='dense':s,p,o,src='a0','r',f'a{i+1}','s'
        elif f=='sparse':s,p,o,src=f'a{i}','r',f'a{i+1}',f's{i}'
        elif f=='functional':s,p,o,src='a0','f',f'a{i+1}','s'
        elif f=='duplicates':s,p,o,src='a0','r',f'a{i%4+1}',f's{i%4}'
        elif f=='chain':s,p,o,src=f'a{i}','r',f'a{i+1}','s'
        else:s,p,o,src=f'a{rng.randrange(8)}',rng.choice(('r','f')),f'a{rng.randrange(8)}',f's{rng.randrange(4)}'
        obs.append(h.Fact(f'r{i}','C',s,p,o,src))
    w=h.Map(entities,roles,tuple(obs));keys=[x.key for x in obs];rng.shuffle(keys)
    old=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(keys),budget=n+n*(n-1)//2)
    build=build_selected_from_explicit_pairs(old.ids,old.compatible,old.forbidden,budget=10**9)
    assert build.ok
    return build.graph,old.work+build.work
def main():
    assert hashlib.sha256((HERE/'ANYTIME_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    rows=[]
    def run(kind,n,f,seed,g,common):
        for factor in (20,50,150):
            b=n*factor
            for name,(ok,l,u,work,exact) in methods(g,b):
                assert work<=b
                rows.append(dict(kind=kind,n=n,family=f,seed=seed,cap=b,method=name,ok=ok,lower=l,upper=u,work=work,exact=exact,common=common))
    for seed in (41051,41057,41077):
        for n in (8,24,64,128):
            for f in FAMILIES:run('synthetic',n,f,seed,fixture(n,f,seed),0)
    h,oracle,*_=load_actual()
    for seed in (41051,41057,41077):
        for n in (8,24,64,128):
            for f in ('dense','sparse','functional','duplicates','chain','mixed'):
                g,common=actual(h,oracle,n,f,seed);run('actual',n,f,seed,g,common)
    (HERE/'ANYTIME_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
