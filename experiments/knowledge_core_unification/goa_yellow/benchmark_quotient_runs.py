import hashlib,json
from itertools import combinations
try:
    from .benchmark_relaxed_quotient import *
    from .quotient_runs import qualified_relaxed_run_quotient
    from .view_representation_selector import _from_verified_edges
except ImportError:
    from benchmark_relaxed_quotient import *
    from quotient_runs import _qualified_run
    from view_representation_selector import _from_verified_edges
LOCK2='499c895091e030eeac40e9d8e48e92ebbf8040af1fc3f6640ca9f692571d90c0'

def run_call(w,v,eb,cap,route,param,verify):
    if __package__:return qualified_relaxed_run_quotient(w,v,eb,owner='owner',total_budget=cap,route=route,**param)
    return _qualified_run(w,v,eb,'owner',cap,param.get('k'),param.get('numerator'),param.get('denominator'),route,verify)

def main():
    assert hashlib.sha256((HERE/'QUOTIENT_RUN_PROTOCOL.md').read_bytes()).hexdigest()==LOCK2
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in (102101,102107):
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb=make_fixture(h,Request,Budget,extract,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                pos={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden}
                verified=verify(w,v,eb,owner='owner');assert verified.ok
                rep,_=_from_verified_edges(w,v,'owner',CAP);assert rep.ok;graph=rep.graph;common=ENTRY+verified.work_units+rep.work
                expected_groups=len({(e.source,e.subject,e.predicate,e.object) for e in v.edges})
                for param in PARAMS:
                    truth=brute(p,param) if n<=12 else structured_truth(w,v,f,param)
                    if n<=12:
                        known=structured_truth(w,v,f,param);assert known is None or known==truth
                    cell=[]
                    def add(factor,mode,search,work,solver,audit,reason,**extra):
                        if search is not None:
                            ws=search.witness;s=len(ws);ps=tuple(frozenset(x) for x in combinations(ws,2))
                            assert search.epistemic_kind=='hypothesis' and not any(x in hard for x in ps)
                            degrees=[sum(x in pos and a in x for x in ps) for a in ws]
                            if 'k' in param:assert all(s-1-d<=param['k']-1 for d in degrees)
                            else:assert all(param['denominator']*d>=param['numerator']*(s-1) for d in degrees)
                            assert tuple(x for x in combinations(ws,2) if frozenset(x) not in pos)==search.missing_pairs
                            if truth is not None:
                                assert s<=truth<=search.upper_bound
                                if search.complete:assert s==truth
                        cell.append(dict(seed=seed,n=n,family=f,criterion='k3' if 'k' in param else 'qc23',factor=factor,mode=mode,ok=search is not None,
                            size=len(search.witness) if search is not None else None,complete=search.complete if search is not None else False,upper=search.upper_bound if search is not None else None,
                            work=work,increment=work-common,solver=solver,audit=audit,reason=reason,common=common,groups=expected_groups,**extra))
                    for factor in (200,1000,5000):
                        total=common+n*factor
                        old=call(w,v,eb,total,'count_pruned',verify,param);assert old.work<=total
                        s=old.solve;q=old.quotient
                        add(factor,'old_count_pruned',s.search if old.ok else None,old.work,s.solver_work if s else 0,s.audit_work if s else 0,old.reason,
                            group_work=old.group_work,parity=old.parity.work if old.parity else 0,reconstruct=s.reconstruction_work if s else 0,
                            partial_groups=sum(0<c<len(g) for c,g in zip(s.counts,q.groups)) if old.ok else 0)
                        for route in ('always_run','singleton_bypass'):
                            r=run_call(w,v,eb,total,route,param,verify);assert r.work<=total
                            if r.ok:
                                assert r.graph_work==rep.work and r.verification_work==verified.work_units
                                assert r.route==('singleton_generic' if route=='singleton_bypass' and expected_groups==n else 'run_quotient')
                                if r.quotient is not None and old.quotient is not None:assert r.quotient==old.quotient
                            s=r.count_solve;q=r.quotient
                            add(factor,'run_'+route,r.search if r.ok else None,r.work,s.solver_work if s else r.generic_solver_work,s.audit_work if s else r.generic_audit_work,r.reason,
                                group_work=r.group_work,gate_work=r.gate_work,parity=r.parity.work if r.parity else 0,reconstruct=s.reconstruction_work if s else 0,
                                partial_groups=sum(0<c<len(g) for c,g in zip(s.counts,q.groups)) if r.ok and s else 0,runs=r.runs,route=r.route)
                        for allocation in ('safe','half','optimistic'):
                            z=generic(graph,n*factor,param,'pruned',allocation);assert z['work']<=n*factor
                            add(factor,'generic_pruned_'+allocation,z['search'],common+z['work'],z['solver'],z['audit'],z['reason'])
                    complete_sizes={r['size'] for r in cell if r['complete']};assert len(complete_sizes)<=1,(f,n,param,complete_sizes)
                    if truth is None and complete_sizes:truth=next(iter(complete_sizes))
                    for r in cell:
                        if truth is not None and r['ok']:assert r['size']<=truth<=r['upper']
                        r['truth']=truth;r['optimal']=r['ok'] and truth is not None and r['size']==truth
                    rows.extend(cell)
    (HERE/'QUOTIENT_RUN_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
