import hashlib,json,random
from itertools import combinations
from pathlib import Path
try:
    from .relaxed_quotient import MODES,qualified_relaxed_quotient,ENTRY
    from .test_grouped_fact_masks import load_actual
    from .benchmark_cardinality_topology import make_fixture as base_fixture,FAMILIES as BF
    from .view_representation_selector import _from_verified_edges
    from .relaxed_core import relaxed_core_max
    from .budget_audit import audit_relaxed_core,worst_case_audit_reserve
except ImportError:
    from relaxed_quotient import MODES,_qualified_relaxed_quotient,ENTRY
    from test_grouped_fact_masks import load_actual
    from benchmark_cardinality_topology import make_fixture as base_fixture,FAMILIES as BF
    from view_representation_selector import _from_verified_edges
    from relaxed_core import relaxed_core_max
    from budget_audit import audit_relaxed_core,worst_case_audit_reserve
HERE=Path(__file__).parent
LOCK='321a5db2aea787bd142924797853ee3b1c01063df8fc50c9e234fd424c5ae33b'
FAMILIES=BF+('partial_count_bridge','duplicate_unknown_blocks')
SEEDS=(101101,101103,101107);SIZES=(8,12,24,64,128);CAP=10**9
PARAMS=({'k':3},{'numerator':2,'denominator':3})

def make_fixture(h,Request,Budget,extract,n,f,seed):
    if f in BF:return base_fixture(h,Request,Budget,extract,n,f,seed)
    entities={x:'T' for x in 'abcd'};roles=(h.Role('r','T','T',False),);obs=[]
    if f=='partial_count_bridge':
        for i in range(3):obs.append(h.Fact(f'a{i}','C','a','r','b','same'))
        for i in range(2):obs.append(h.Fact(f'b{i}','C','c','r','d','same'))
        for i in range(n-5):obs.append(h.Fact(f'c{i:03d}','C','b','r','c','same'))
    else:
        rng=random.Random(seed+n);a=rng.randrange(max(1,n//3),max(2,2*n//3)+1)
        for i in range(a):obs.append(h.Fact(f'a{i:03d}','C','a','r','b','same'))
        for i in range(n-a):obs.append(h.Fact(f'b{i:03d}','C','c','r','d','same'))
    w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
    req=Request('owner',w.version,'C',('r',),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=Budget(max_work_units=CAP,max_edges=n,max_nodes=8,max_seeds=8,max_roles=8,max_rows=n,max_lookups=16,max_role_checks=16)
    v=extract(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb

def call(w,v,eb,cap,mode,verify,param):
    if __package__:return qualified_relaxed_quotient(w,v,eb,owner='owner',total_budget=cap,mode=mode,**param)
    return _qualified_relaxed_quotient(w,v,eb,'owner',cap,param.get('k'),param.get('numerator'),param.get('denominator'),mode,verify)

def generic(graph,remaining,param,mode,allocation):
    kind='relaxed_core_kplex' if 'k' in param else 'relaxed_core_qc'
    reserve=worst_case_audit_reserve(graph.size,kind,**param)
    reserve=reserve if allocation=='safe' else min(reserve,remaining//2) if allocation=='half' else 0
    if reserve>remaining:return dict(search=None,work=0,solver=0,audit=0,reason='audit_reserve')
    sb=remaining-reserve
    r=relaxed_core_max(graph,sb,mode=mode,**param);a=audit_relaxed_core(graph,r,solver_budget=sb,audit_budget=remaining-r.search.work,mode=mode,**param)
    return dict(search=r.search if a.ok else None,work=r.search.work+a.work,solver=r.search.work,audit=a.work,reason=r.search.status if a.ok else a.status)

def brute(p,param):
    pos={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden};best=0
    for s in range(len(p.ids)+1):
        for vs in combinations(p.ids,s):
            pairs=tuple(frozenset(x) for x in combinations(vs,2))
            if any(x in hard for x in pairs):continue
            d=[sum(x in pos and a in x for x in pairs) for a in vs]
            if 'k' in param:valid=all(s-1-x<=param['k']-1 for x in d)
            else:valid=all(param['denominator']*x>=param['numerator']*(s-1) for x in d)
            if valid:best=max(best,s)
    return best

def structured_truth(w,v,f,param):
    n=len(v.edges)
    if f in ('dense','duplicate_source'):return n
    if f=='sparse':return min(n,3) if 'k' in param else 1
    if f=='forbidden_heavy':return 1
    if f=='multi_source_proposition':
        counts={}
        for e in v.edges:
            p=e.subject,e.predicate,e.object;counts[p]=counts.get(p,0)+1
        return max(counts.values())
    if f=='partial_count_bridge':return n-1 if 'k' in param or n<10 else n
    if f=='duplicate_unknown_blocks':
        a=sum(e.subject=='a' for e in v.edges);b=n-a
        return max(a,b,min(a,2)+min(b,2)) if 'k' in param else max(a,b)
    return None

def main():
    assert hashlib.sha256((HERE/'RELAXED_QUOTIENT_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb=make_fixture(h,Request,Budget,extract,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                pos={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden}
                verified=verify(w,v,eb,owner='owner');assert verified.ok
                rep,_=_from_verified_edges(w,v,'owner',CAP);assert rep.ok;graph=rep.graph
                common=ENTRY+verified.work_units+rep.work
                expected_groups=len({(e.source,e.subject,e.predicate,e.object) for e in v.edges})
                for param in PARAMS:
                    truth=brute(p,param) if n<=12 else structured_truth(w,v,f,param)
                    if n<=12:
                        known=structured_truth(w,v,f,param);assert known is None or known==truth,(f,n,param,known,truth)
                    cell=[]
                    def add(factor,mode,search,work,solver,audit,reason,**extra):
                        if search is not None:
                            ws=search.witness;s=len(ws);ps=tuple(frozenset(x) for x in combinations(ws,2))
                            assert search.epistemic_kind=='hypothesis' and not any(x in hard for x in ps)
                            degrees=[sum(x in pos and a in x for x in ps) for a in ws]
                            if 'k' in param:assert all(s-1-d<=param['k']-1 for d in degrees)
                            else:assert all(param['denominator']*d>=param['numerator']*(s-1) for d in degrees)
                            missing=tuple(x for x in combinations(ws,2) if frozenset(x) not in pos);assert missing==search.missing_pairs
                            if truth is not None:
                                assert s<=truth<=search.upper_bound
                                if search.complete:assert s==truth
                        cell.append(dict(seed=seed,n=n,family=f,criterion='k3' if 'k' in param else 'qc23',factor=factor,mode=mode,
                                         ok=search is not None,size=len(search.witness) if search is not None else None,complete=search.complete if search is not None else False,
                                         upper=search.upper_bound if search is not None else None,work=work,increment=work-common,solver=solver,audit=audit,
                                         reason=reason,common=common,groups=expected_groups,**extra))
                    for factor in (200,1000,5000):
                        total=common+n*factor
                        for mode in MODES:
                            r=call(w,v,eb,total,mode,verify,param);assert r.work<=total
                            if r.ok:
                                assert r.graph_work==rep.work and r.verification_work==verified.work_units and r.quotient.size==expected_groups
                            q=r.quotient;s=r.solve
                            partial=sum(0<c<len(g) for c,g in zip(s.counts,q.groups)) if r.ok else 0
                            add(factor,mode,s.search if r.ok else None,r.work,s.solver_work if s else 0,s.audit_work if s else 0,r.reason,
                                group_work=r.group_work,parity=r.parity.work if r.parity else 0,reconstruct=s.reconstruction_work if s else 0,
                                partial_groups=partial,nodes=s.nodes if s else 0,reductions=s.capacity_reductions if s else 0,saturations=s.saturation_steps if s else 0)
                        for mode in ('pruned','seeded'):
                            for allocation in ('safe','half','optimistic'):
                                z=generic(graph,n*factor,param,mode,allocation);assert z['work']<=n*factor
                                add(factor,'generic_'+mode+'_'+allocation,z['search'],common+z['work'],z['solver'],z['audit'],z['reason'])
                    complete_sizes={r['size'] for r in cell if r['complete']}
                    assert len(complete_sizes)<=1,(f,n,param,complete_sizes)
                    if truth is None and complete_sizes:truth=next(iter(complete_sizes))
                    for r in cell:
                        if truth is not None and r['ok']:assert r['size']<=truth<=r['upper']
                        r['truth']=truth;r['optimal']=r['ok'] and truth is not None and r['size']==truth
                    rows.extend(cell)
    (HERE/'RELAXED_QUOTIENT_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
