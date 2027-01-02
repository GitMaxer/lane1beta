import hashlib,json,random
from itertools import combinations
from pathlib import Path
try:
    from .source_set_topk import _qualified_source_sets
    from .source_threshold_topk import _qualified_threshold,MODES as THRESHOLD
    from .benchmark_focus_topk import make_fixture as base,FAMILIES as BF,FOCUS,load_actual,CAP,ENTRY
    from .test_source_set_topk import exact_sets
    from .view_representation_selector import _from_verified_edges
except ImportError:
    from source_set_topk import _qualified_source_sets
    from source_threshold_topk import _qualified_threshold,MODES as THRESHOLD
    from benchmark_focus_topk import make_fixture as base,FAMILIES as BF,FOCUS,load_actual,CAP,ENTRY
    from test_source_set_topk import exact_sets
    from view_representation_selector import _from_verified_edges
HERE=Path(__file__).parent
LOCK='d01e32a6c8e1eb6c294f2eb732097dfcfbedbc9a67d2f22d002c33eba16951f5'
if __package__:
    from .benchmark_source_set_topk import make_fixture,FAMILIES
else:
    from benchmark_source_set_topk import make_fixture,FAMILIES
def main():
    assert hashlib.sha256((HERE/'SOURCE_THRESHOLD_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,R,B,E,V=load_actual();rows=[]
    for seed in (114101,114127,114139):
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
                    for mode in ('topology_heap','forced_source_heap')+THRESHOLD:
                        if mode in THRESHOLD:
                            t=_qualified_threshold(w,v,eb,'owner',total,FOCUS,5,mode,V);z=t.result
                            extra=dict(skips=t.preflight_skips,seed_exact=t.seed_exact,searched=t.searched,omissions=t.omission_proofs,selected_exact=t.selected_exact,decision_calls=t.decision_calls)
                        else:z=_qualified_source_sets(w,v,eb,'owner',total,FOCUS,5,mode,V);extra={}
                        assert z.work<=total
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
                            alternatives=[(a.object,a.sources,a.cardinality,a.upper_bound,a.conditional_optimal) for a in z.alternatives],frontier=z.multi_frontier_upper,**extra))
                ranks={tuple((a[0],tuple(a[1]),a[2]) for a in r['alternatives']) for r in cell if r['rank']};assert len(ranks)<=1,(seed,n,f,ranks)
                rows.extend(cell)
    (HERE/'SOURCE_THRESHOLD_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
