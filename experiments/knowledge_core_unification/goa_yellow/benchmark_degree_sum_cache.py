import hashlib,json,random
from itertools import combinations
from pathlib import Path
try:
    from .benchmark_weighted_core import (make_fixture as base_fixture,FAMILIES as BF,load_actual,SIZES,CAP,ENTRY,brute,structured_truth,generic,call as active_call,run_call,delta_call)
    from .view_representation_selector import _from_verified_edges
    from .cached_core_query import qualified_cached_core
    from .degree_sum_cache import MODES,CacheStats,DegreeSumCache
    from .weighted_core_sum import SumStats,ActiveCaps,potential_degree
    from .grouped_fact_masks import _Meter
except ImportError:
    from benchmark_weighted_core import (make_fixture as base_fixture,FAMILIES as BF,load_actual,SIZES,CAP,ENTRY,brute,structured_truth,generic,call as active_call,run_call,delta_call)
    from view_representation_selector import _from_verified_edges
    from cached_core_query import _qualified_cached
    from degree_sum_cache import MODES,CacheStats,DegreeSumCache
    from weighted_core_sum import SumStats,ActiveCaps,potential_degree
    from grouped_fact_masks import _Meter
HERE=Path(__file__).parent
LOCK='3a8b20e7fbfee4ddd2090edecf65e5340c248f18d6b9873acfe6dd02a8701ad2'
FAMILIES=BF+('deletion_dense','sparse_cap0')
PARAMS=({'k':3},{'numerator':2,'denominator':3})

def make_fixture(h,Request,Budget,extract,n,f,seed):
    if f in BF:return base_fixture(h,Request,Budget,extract,n,f,seed)
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    entities={f'a{i}':'T' for i in range(n+10)};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False));obs=[]
    for i in range(n):
        if f=='deletion_dense':
            if i<2*n//3:a,p,b,s='a0','r',f'a{1+i%max(2,n//6)}','dense'
            else:a,p,b,s=f'a{i}','r',f'a{i+1}',f'sparse{i}'
        else:
            if i%4<3:a,p,b,s='a0','f',f'a{1+i%max(2,n//4)}','same'
            else:a,p,b,s='a0','r',f'a{1+i%max(2,n//4)}','same'
        obs.append(h.Fact(f'r{i:04d}','C',a,p,b,s))
    w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
    req=Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=Budget(max_work_units=CAP,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects)+4,max_roles=8,max_rows=n,
              max_lookups=max(16,len(subjects)*len(roles)),max_role_checks=max(16,len(subjects)*len(roles)))
    v=extract(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb

def call(w,v,eb,cap,solver,mode,route,verify,param):
    if __package__:return qualified_cached_core(w,v,eb,owner='owner',total_budget=cap,solver=solver,sum_mode=mode,route=route,**param)
    return _qualified_cached(w,v,eb,'owner',cap,param.get('k'),param.get('numerator'),param.get('denominator'),route,solver,mode,verify)

def microbench():
    records=[]
    for seed in (106101,106107,106109):
        for n in (32,128,512):
            for density in (.05,.5,.95):
                rng=random.Random(seed*10000+n*10+int(density*100));rows=[0]*n
                for i,j in combinations(range(n),2):
                    if rng.random()<density:rows[i]|=1<<j;rows[j]|=1<<i
                allmask=(1<<n)-1;nonadj=tuple(allmask&~p&~(1<<i) for i,p in enumerate(rows))
                for fraction in (.25,1.0):
                    caps=[rng.randrange(1,9) if rng.random()<fraction else 0 for _ in range(n)]
                    inds=[i for i,a in enumerate(caps) if a];rng.shuffle(inds)
                    # Predetermined 1/4/8 query waves, drop 1..n/32 groups
                    # between waves; identical active cap inputs across modes.
                    for waves in (1,4,8):
                        batches=[];current=inds.copy()
                        for wave in range(waves):
                            queries=tuple(sorted(current));drops=tuple(current[:max(1,n//32)]) if wave+1<waves else ()
                            batches.append((queries,drops));current=current[len(drops):]
                        for mode in MODES:
                            for method in ('active','cache'):
                                m=_Meter(10**9,n);stats=SumStats() if method=='active' else CacheStats()
                                c=ActiveCaps(caps.copy(),m,stats) if method=='active' else DegreeSumCache(rows,nonadj,caps.copy(),m,mode,stats)
                                checkcaps=caps.copy()
                                for queries,drops in batches:
                                    for i in queries:
                                        expected=checkcaps[i]-1+sum(checkcaps[j] for j in range(n) if rows[i]>>j&1)
                                        got=potential_degree(rows,nonadj,i,c,m,mode,stats) if method=='active' else c.degree(i,m)
                                        assert got==expected
                                    for i in drops:
                                        if method=='active':c.drop(i,m,stats)
                                        else:c.decrease(i,0,m)
                                        checkcaps[i]=0
                                records.append(dict(seed=seed,n=n,density=density,fraction=fraction,waves=waves,mode=mode,method=method,work=m.work,
                                    terms=stats.terms if method=='active' else stats.compile_terms,watchers=0 if method=='active' else stats.watcher_terms,
                                    hits=0 if method=='active' else stats.hits,updates=stats.active_updates if method=='active' else stats.updates))
    (HERE/'DEGREE_CACHE_MICRO.json').write_text(json.dumps(records,separators=(',',':')))

def main():
    assert hashlib.sha256((HERE/'WEIGHTED_DEGREE_CACHE_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    microbench()
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in (106101,106107):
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
                        cell.append(dict(seed=seed,n=n,family=f,criterion='k3' if 'k' in param else 'qc23',factor=factor,mode=mode,ok=search is not None,
                            size=len(search.witness) if search is not None else None,complete=search.complete if search is not None else False,upper=search.upper_bound if search is not None else None,
                            work=work,increment=work-common,solver=solver,audit=audit,reason=reason,common=common,groups=expected_groups,**extra))
                    def add_run(factor,mode,r,extra=None):
                        assert r.work<=common+n*factor;s=r.count_solve;q=r.quotient
                        add(factor,mode,r.search if r.ok else None,r.work,s.solver_work if s else r.generic_solver_work,s.audit_work if s else r.generic_audit_work,r.reason,
                            partial_groups=sum(0<c<len(g) for c,g in zip(s.counts,q.groups)) if r.ok and s else 0,route=r.route,**(extra or {}))
                    def cache_extra(z):return dict(active_builds=z.cache.active_builds,compiled_positive=z.cache.compiled_positive,compiled_complement=z.cache.compiled_complement,
                        hits=z.cache.hits,compile_terms=z.cache.compile_terms,updates=z.cache.updates,watcher_terms=z.cache.watcher_terms,invalidations=z.cache.invalidations)
                    for factor in (200,1000,5000):
                        total=common+n*factor
                        for mode in MODES:
                            z=call(w,v,eb,total,'count',mode,'singleton_bypass',verify,param);add_run(factor,'cache_count_'+mode,z.result,cache_extra(z))
                            z=active_call(w,v,eb,total,'count',mode,'singleton_bypass',verify,param);add_run(factor,'active_count_'+mode,z.result)
                        r=run_call(w,v,eb,total,'singleton_bypass',param,verify);add_run(factor,'old_count_auto',r)
                        for allocation in ('safe','half','optimistic'):
                            z=generic(graph,n*factor,param,'pruned',allocation)
                            add(factor,'generic_pruned_'+allocation,z['search'],common+z['work'],z['solver'],z['audit'],z['reason'])
                        if 'k' in param:
                            for mode in MODES:
                                z=call(w,v,eb,total,'support_delta',mode,'always_run',verify,param);add_run(factor,'cache_delta_'+mode,z.result,cache_extra(z))
                                z=active_call(w,v,eb,total,'support_delta',mode,'always_run',verify,param);add_run(factor,'active_delta_'+mode,z.result)
                            z=delta_call(w,v,eb,total,'delta_pruned',verify);add_run(factor,'old_delta_pruned',z.result)
                    complete_sizes={r['size'] for r in cell if r['complete']};assert len(complete_sizes)<=1,(f,n,param,complete_sizes)
                    if truth is None and complete_sizes:truth=next(iter(complete_sizes))
                    for r in cell:
                        if truth is not None and r['ok']:assert r['size']<=truth<=r['upper']
                        r['truth']=truth;r['optimal']=r['ok'] and truth is not None and r['size']==truth
                    rows.extend(cell)
    (HERE/'WEIGHTED_DEGREE_CACHE_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
