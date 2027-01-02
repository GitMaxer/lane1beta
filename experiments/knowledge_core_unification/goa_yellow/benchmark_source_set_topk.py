import hashlib,json,random
from itertools import combinations
from pathlib import Path
try:
    from .source_set_topk import _qualified_source_sets,MODES
    from .benchmark_focus_topk import make_fixture as base,FAMILIES as BF,FOCUS,load_actual,CAP,ENTRY
    from .test_source_set_topk import exact_sets
    from .view_representation_selector import _from_verified_edges
except ImportError:
    from source_set_topk import _qualified_source_sets,MODES
    from benchmark_focus_topk import make_fixture as base,FAMILIES as BF,FOCUS,load_actual,CAP,ENTRY
    from test_source_set_topk import exact_sets
    from view_representation_selector import _from_verified_edges
HERE=Path(__file__).parent
LOCK='4885a795bf316c61a84e0e80528f31056694572fcf4a21555b8895eb638fb37d'
FAMILIES=BF+('many_source_ties','skew_source_weights')
def make_fixture(h,R,B,E,n,f,seed):
    if f in BF:return base(h,R,B,E,n,f,seed)
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    entities={f'a{i}':'T' for i in range(2*n+20)};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False));obs=[]
    focal=max(4,3*n//4)
    for i in range(n):
        if i<focal:
            a,p,b='a0','f',f'a{1+i%2}'
            src=f's{i:03d}' if f=='many_source_ties' or i<4 else (f's{i%max(4,n//8):03d}' if i%3 else 's000')
        else:a,p,b='a0','r',f'a{3+i%8}';src=f's{i%max(4,n//8):03d}'
        obs.append(h.Fact(f'r{i:04d}','C',a,p,b,src))
    rng.shuffle(obs);w=h.Map(entities,roles,tuple(obs));subjects=('a0',)
    req=R('owner',w.version,'C',tuple(r.name for r in roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=B(max_work_units=CAP,max_edges=n,max_nodes=2*n+20,max_seeds=16,max_roles=16,max_rows=n,max_lookups=32,max_role_checks=32)
    v=E(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb

def main():
    assert hashlib.sha256((HERE/'SOURCE_SET_TOPK_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,R,B,E,V=load_actual();rows=[]
    for seed in (113101,113127,113139):
        for n in (12,32,96):
            for f in FAMILIES:
                w,v,eb=make_fixture(h,R,B,E,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                pos={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden}
                verified=V(w,v,eb,owner='owner');assert verified.ok
                rep,_=_from_verified_edges(w,v,'owner',CAP);assert rep.ok;graph=rep.graph;common=ENTRY+verified.work_units+rep.work
                truth=exact_sets(graph,v) if n==12 else None;byid={e.id:e for e in v.edges};cell=[]
                for factor in (100,300,1000):
                    total=common+n*factor
                    for mode in MODES:
                        z=_qualified_source_sets(w,v,eb,'owner',total,FOCUS,5,mode,V);assert z.work<=total
                        for a in z.alternatives:
                            assert len(a.witness)==a.cardinality and a.excluded_rows==n-a.cardinality and a.minimum_excluded_lower==n-a.upper_bound
                            ps=tuple(frozenset(x) for x in combinations(a.witness,2));assert all(x in pos and x not in hard for x in ps)
                            assert {byid[x].object for x in a.witness if (byid[x].subject,byid[x].predicate)==FOCUS}=={a.object}
                            assert a.sources==tuple(sorted({byid[x].source for x in a.witness}))
                            if truth is not None:
                                assert a.cardinality<=truth[a.object,a.sources]<=a.upper_bound
                                if a.conditional_optimal:assert a.cardinality==truth[a.object,a.sources]
                        if z.ranking_complete and truth is not None:
                            expected=tuple((o,src,truth[o,src]) for o,src in sorted(truth,key=lambda x:(-truth[x],x))[:5]);assert tuple((a.object,a.sources,a.cardinality) for a in z.alternatives)==expected
                            assert z.total_signatures==len(truth)
                        cell.append(dict(seed=seed,n=n,family=f,factor=factor,mode=mode,ok=z.ok,rank=z.ranking_complete,total_signatures=z.total_signatures,singletons=z.singleton_count,single_bounds=z.singleton_bounds_verified,multi_objects=z.multi_objects_verified,output=len(z.alternatives),exact_out=sum(a.conditional_optimal for a in z.alternatives),
                            cardinality=sum(a.cardinality for a in z.alternatives),excluded=sum(a.excluded_rows for a in z.alternatives),work=z.work,increment=z.work-common,solver=z.solver_work,audit=z.audit_work,reason=z.reason,
                            alternatives=[(a.object,a.sources,a.cardinality,a.upper_bound,a.conditional_optimal) for a in z.alternatives],frontier=z.multi_frontier_upper))
                ranks={tuple((a[0],tuple(a[1]),a[2]) for a in r['alternatives']) for r in cell if r['rank']};assert len(ranks)<=1,(seed,n,f,ranks)
                rows.extend(cell)
    (HERE/'SOURCE_SET_TOPK_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
