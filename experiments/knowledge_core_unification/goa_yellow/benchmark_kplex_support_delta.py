import hashlib,json,random
from itertools import combinations
from pathlib import Path
try:
    from .benchmark_kplex_support import (load_actual,make_fixture as base_fixture,FAMILIES as BF,SIZES,CAP,ENTRY,brute,structured_truth,generic,call as support_call,run_call,PARAM)
    from .view_representation_selector import _from_verified_edges
    from .kplex_support_delta import MODES,qualified_k3_support_delta
except ImportError:
    from benchmark_kplex_support import (load_actual,make_fixture as base_fixture,FAMILIES as BF,SIZES,CAP,ENTRY,brute,structured_truth,generic,call as support_call,run_call,PARAM)
    from view_representation_selector import _from_verified_edges
    from kplex_support_delta import MODES,_qualified_delta
HERE=Path(__file__).parent
LOCK='8a4d329c41ce664c6372053811573336572f722e557ebbb907fbadaff43c05dd'
FAMILIES=BF+('complement_path3','complement_cycle4')

def make_fixture(h,Request,Budget,extract,n,f,seed):
    if f in BF:return base_fixture(h,Request,Budget,extract,n,f,seed)
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    entities={x:'T' for x in 'abcdef'};roles=(h.Role('r','T','T',False),)
    tags=(('a','b'),('c','d'),('a','e')) if f=='complement_path3' else (('a','c'),('b','d'),('c','a'),('d','b'))
    obs=[]
    for i in range(n):
        a,b=tags[i] if i<len(tags) else rng.choice(tags)
        obs.append(h.Fact(f'r{i:04d}','C',a,'r',b,'one'))
    w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
    req=Request('owner',w.version,'C',('r',),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=Budget(max_work_units=CAP,max_edges=n,max_nodes=12,max_seeds=8,max_roles=8,max_rows=n,max_lookups=16,max_role_checks=16)
    v=extract(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb

def call(w,v,eb,cap,mode,verify):
    if __package__:return qualified_k3_support_delta(w,v,eb,owner='owner',total_budget=cap,mode=mode)
    return _qualified_delta(w,v,eb,'owner',cap,mode,verify)

def main():
    assert hashlib.sha256((HERE/'KPLEX_SUPPORT_DELTA_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in (104101,104107):
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb=make_fixture(h,Request,Budget,extract,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                pos={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden}
                verified=verify(w,v,eb,owner='owner');assert verified.ok
                rep,_=_from_verified_edges(w,v,'owner',CAP);assert rep.ok;graph=rep.graph;common=ENTRY+verified.work_units+rep.work
                expected_groups=len({(e.source,e.subject,e.predicate,e.object) for e in v.edges})
                truth=brute(p,PARAM) if n<=12 else structured_truth(w,v,f,PARAM);cell=[]
                def add(factor,mode,search,work,solver,audit,reason,**extra):
                    if search is not None:
                        ws=search.witness;s=len(ws);ps=tuple(frozenset(x) for x in combinations(ws,2))
                        assert search.epistemic_kind=='hypothesis' and not any(x in hard for x in ps)
                        degrees=[sum(x in pos and a in x for x in ps) for a in ws];assert all(s-1-d<=2 for d in degrees)
                        assert tuple(x for x in combinations(ws,2) if frozenset(x) not in pos)==search.missing_pairs
                        if truth is not None:
                            assert s<=truth<=search.upper_bound
                            if search.complete:assert s==truth
                    cell.append(dict(seed=seed,n=n,family=f,factor=factor,mode=mode,ok=search is not None,size=len(search.witness) if search is not None else None,
                        complete=search.complete if search is not None else False,upper=search.upper_bound if search is not None else None,work=work,increment=work-common,
                        solver=solver,audit=audit,reason=reason,common=common,groups=expected_groups,**extra))
                for factor in (200,1000,5000):
                    total=common+n*factor
                    for mode in MODES:
                        z=call(w,v,eb,total,mode,verify);r=z.result;assert r.work<=total and z.delta.steps==z.delta.rollbacks and z.delta.max_touched<=7
                        s=r.count_solve;q=r.quotient
                        if r.ok:assert q.size==expected_groups and r.graph_work==rep.work and r.verification_work==verified.work_units
                        add(factor,mode,r.search if r.ok else None,r.work,s.solver_work if s else 0,s.audit_work if s else 0,r.reason,
                            group_work=r.group_work,parity=r.parity.work if r.parity else 0,reconstruct=s.reconstruction_work if s else 0,
                            partial_groups=sum(0<c<len(g) for c,g in zip(s.counts,q.groups)) if r.ok else 0,nodes=s.nodes if s else 0,
                            reductions=s.capacity_reductions if s else 0,forces=s.saturation_steps if s else 0,
                            steps=z.delta.steps,rollbacks=z.delta.rollbacks,touched=z.delta.touched,max_touched=z.delta.max_touched)
                    for mode in ('support_direct','support_pruned'):
                        r=support_call(w,v,eb,total,mode,verify);assert r.work<=total;s=r.count_solve;q=r.quotient
                        add(factor,mode,r.search if r.ok else None,r.work,s.solver_work if s else 0,s.audit_work if s else 0,r.reason,
                            group_work=r.group_work,parity=r.parity.work if r.parity else 0,reconstruct=s.reconstruction_work if s else 0,
                            partial_groups=sum(0<c<len(g) for c,g in zip(s.counts,q.groups)) if r.ok else 0,nodes=s.nodes if s else 0)
                    for route in ('always_run','singleton_bypass'):
                        r=run_call(w,v,eb,total,route,PARAM,verify);assert r.work<=total;s=r.count_solve;q=r.quotient
                        add(factor,'count_'+route,r.search if r.ok else None,r.work,s.solver_work if s else r.generic_solver_work,s.audit_work if s else r.generic_audit_work,r.reason,
                            group_work=r.group_work,gate_work=r.gate_work,parity=r.parity.work if r.parity else 0,reconstruct=s.reconstruction_work if s else 0,
                            partial_groups=sum(0<c<len(g) for c,g in zip(s.counts,q.groups)) if r.ok and s else 0)
                    for allocation in ('safe','half','optimistic'):
                        z=generic(graph,n*factor,PARAM,'pruned',allocation)
                        add(factor,'generic_pruned_'+allocation,z['search'],common+z['work'],z['solver'],z['audit'],z['reason'])
                complete_sizes={r['size'] for r in cell if r['complete']};assert len(complete_sizes)<=1,(f,n,complete_sizes)
                if truth is None and complete_sizes:truth=next(iter(complete_sizes))
                for r in cell:
                    if truth is not None and r['ok']:assert r['size']<=truth<=r['upper']
                    r['truth']=truth;r['optimal']=r['ok'] and truth is not None and r['size']==truth
                rows.extend(cell)
    (HERE/'KPLEX_SUPPORT_DELTA_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
