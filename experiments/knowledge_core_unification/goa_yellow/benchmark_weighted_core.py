import hashlib,json,random
from itertools import combinations
from pathlib import Path
try:
    from .benchmark_kplex_support_delta import make_fixture,FAMILIES
    from .benchmark_relaxed_quotient import load_actual,SIZES,CAP,ENTRY,brute,structured_truth,generic
    from .benchmark_quotient_runs import run_call
    from .benchmark_kplex_support import call as support_call
    from .benchmark_kplex_support_delta import call as delta_call
    from .view_representation_selector import _from_verified_edges
    from .weighted_core_query import qualified_weighted_core
    from .weighted_core_sum import MODES,ActiveCaps,SumStats,potential_degree
    from .grouped_fact_masks import _Meter
except ImportError:
    from benchmark_kplex_support_delta import make_fixture,FAMILIES
    from benchmark_relaxed_quotient import load_actual,SIZES,CAP,ENTRY,brute,structured_truth,generic
    from benchmark_quotient_runs import run_call
    from benchmark_kplex_support import call as support_call
    from benchmark_kplex_support_delta import call as delta_call
    from view_representation_selector import _from_verified_edges
    from weighted_core_query import _qualified_weighted
    from weighted_core_sum import MODES,ActiveCaps,SumStats,potential_degree
    from grouped_fact_masks import _Meter
HERE=Path(__file__).parent
LOCK='48b2b617831ccd181e8b28b137e6c488f7809d2eec53f2921c192c20411c25c0'
PARAMS=({'k':3},{'numerator':2,'denominator':3})

def call(w,v,eb,cap,solver,mode,route,verify,param):
    if __package__:return qualified_weighted_core(w,v,eb,owner='owner',total_budget=cap,solver=solver,sum_mode=mode,route=route,**param)
    return _qualified_weighted(w,v,eb,'owner',cap,param.get('k'),param.get('numerator'),param.get('denominator'),route,solver,mode,verify)

def microbench():
    rows=[]
    for seed in (105101,105107,105109):
        for n in (32,128,512):
            for density in (.05,.5,.95):
                rng=random.Random(seed*10000+n*10+int(density*100));positive=[0]*n
                for i,j in combinations(range(n),2):
                    if rng.random()<density:positive[i]|=1<<j;positive[j]|=1<<i
                allmask=(1<<n)-1;nonadj=tuple(allmask&~p&~(1<<i) for i,p in enumerate(positive))
                for fraction in (.1,.5,1.):
                    caps=[rng.randrange(1,9) if rng.random()<fraction else 0 for _ in range(n)]
                    expect=[a-1+sum(caps[j] for j in range(n) if positive[i]>>j&1) if a else None for i,a in enumerate(caps)]
                    for mode in MODES:
                        m=_Meter(10**9,n);stats=SumStats();a=ActiveCaps(caps.copy(),m,stats)
                        for i,c in enumerate(caps):
                            if c:assert potential_degree(positive,nonadj,i,a,m,mode,stats)==expect[i]
                        rows.append(dict(seed=seed,n=n,density=density,fraction=fraction,mode=mode,work=m.work,terms=stats.terms,positive=stats.positive_calls,complement=stats.complement_calls))
    (HERE/'WEIGHTED_CORE_MICRO.json').write_text(json.dumps(rows,separators=(',',':')))

def main():
    assert hashlib.sha256((HERE/'WEIGHTED_CORE_SUM_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    microbench()
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in (105101,105107):
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb=make_fixture(h,Request,Budget,extract,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                pos={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden}
                verified=verify(w,v,eb,owner='owner');assert verified.ok
                rep,_=_from_verified_edges(w,v,'owner',CAP);assert rep.ok;graph=rep.graph;common=ENTRY+verified.work_units+rep.work
                expected_groups=len({(e.source,e.subject,e.predicate,e.object) for e in v.edges})
                for param in PARAMS:
                    truth=brute(p,param) if n<=12 else structured_truth(w,v,f,param);cell=[]
                    def add(factor,mode,search,work,solver,audit,reason,**extra):
                        if search is not None:
                            ws=search.witness;s=len(ws);ps=tuple(frozenset(x) for x in combinations(ws,2))
                            assert search.epistemic_kind=='hypothesis' and not any(x in hard for x in ps)
                            degrees=[sum(x in pos and a in x for x in ps) for a in ws]
                            if 'k' in param:assert all(s-1-d<=2 for d in degrees)
                            else:assert all(3*d>=2*(s-1) for d in degrees)
                            assert tuple(x for x in combinations(ws,2) if frozenset(x) not in pos)==search.missing_pairs
                            if truth is not None:
                                assert s<=truth<=search.upper_bound
                                if search.complete:assert s==truth
                        cell.append(dict(seed=seed,n=n,family=f,criterion='k3' if 'k' in param else 'qc23',factor=factor,mode=mode,
                            ok=search is not None,size=len(search.witness) if search is not None else None,complete=search.complete if search is not None else False,
                            upper=search.upper_bound if search is not None else None,work=work,increment=work-common,solver=solver,audit=audit,reason=reason,
                            common=common,groups=expected_groups,**extra))
                    def add_run(factor,mode,r,extra=None):
                        assert r.work<=common+n*factor;s=r.count_solve;q=r.quotient
                        add(factor,mode,r.search if r.ok else None,r.work,s.solver_work if s else r.generic_solver_work,s.audit_work if s else r.generic_audit_work,r.reason,
                            partial_groups=sum(0<c<len(g) for c,g in zip(s.counts,q.groups)) if r.ok and s else 0,route=r.route,**(extra or {}))
                    for factor in (200,1000,5000):
                        total=common+n*factor
                        for mode in MODES:
                            z=call(w,v,eb,total,'count',mode,'singleton_bypass',verify,param);r=z.result
                            add_run(factor,'count_'+mode+'_auto',r,dict(active_builds=z.sums.active_builds,active_updates=z.sums.active_updates,terms=z.sums.terms,positive=z.sums.positive_calls,complement=z.sums.complement_calls))
                        z=call(w,v,eb,total,'count','minimum','always_run',verify,param);r=z.result
                        add_run(factor,'count_minimum_always',r,dict(active_builds=z.sums.active_builds,active_updates=z.sums.active_updates,terms=z.sums.terms,positive=z.sums.positive_calls,complement=z.sums.complement_calls))
                        for route in ('always_run','singleton_bypass'):
                            r=run_call(w,v,eb,total,route,param,verify);add_run(factor,'old_count_'+route,r)
                        for allocation in ('safe','half','optimistic'):
                            z=generic(graph,n*factor,param,'pruned',allocation)
                            add(factor,'generic_pruned_'+allocation,z['search'],common+z['work'],z['solver'],z['audit'],z['reason'])
                        if 'k' in param:
                            for mode in MODES:
                                z=call(w,v,eb,total,'support_delta',mode,'always_run',verify,param);r=z.result
                                add_run(factor,'delta_'+mode,r,dict(active_builds=z.sums.active_builds,active_updates=z.sums.active_updates,terms=z.sums.terms,positive=z.sums.positive_calls,complement=z.sums.complement_calls))
                            z=delta_call(w,v,eb,total,'delta_pruned',verify);add_run(factor,'old_delta_pruned',z.result)
                            r=support_call(w,v,eb,total,'support_pruned',verify);add_run(factor,'old_support_pruned',r)
                    complete_sizes={r['size'] for r in cell if r['complete']};assert len(complete_sizes)<=1,(f,n,param,complete_sizes)
                    if truth is None and complete_sizes:truth=next(iter(complete_sizes))
                    for r in cell:
                        if truth is not None and r['ok']:assert r['size']<=truth<=r['upper']
                        r['truth']=truth;r['optimal']=r['ok'] and truth is not None and r['size']==truth
                    rows.extend(cell)
    (HERE/'WEIGHTED_CORE_SUM_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
