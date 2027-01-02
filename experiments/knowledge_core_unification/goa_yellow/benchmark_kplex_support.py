import hashlib,json,random
from itertools import combinations
try:
    from .benchmark_relaxed_quotient import (load_actual,make_fixture as base_fixture,FAMILIES as BF,SIZES,CAP,ENTRY,brute,structured_truth,generic)
    from .view_representation_selector import _from_verified_edges
    from .benchmark_quotient_runs import run_call
    from .kplex_support import MODES,qualified_k3_support
except ImportError:
    from benchmark_relaxed_quotient import (load_actual,make_fixture as base_fixture,FAMILIES as BF,SIZES,CAP,ENTRY,brute,structured_truth,generic)
    from view_representation_selector import _from_verified_edges
    from benchmark_quotient_runs import run_call
    from kplex_support import MODES,_qualified_k3_support
from pathlib import Path
HERE=Path(__file__).parent
LOCK='258c85c725e7e490ddbd20531817b12dfd7b7b953bd45dcbbc53b3485d72326a'
FAMILIES=BF+('duplicate_mesh','duplicate_grid')
PARAM={'k':3}

def make_fixture(h,Request,Budget,extract,n,f,seed):
    if f in BF:return base_fixture(h,Request,Budget,extract,n,f,seed)
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    entities={f'a{i}':'T' for i in range(12)};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False),h.Role('s','T','T',False))
    q=max(3,min(16,n//3));tags=[]
    if f=='duplicate_mesh':
        while len(tags)<q:
            tag=(f's{rng.randrange(2)}',f'a{rng.randrange(5)}',rng.choice(('f','r','s')),f'a{rng.randrange(6)}')
            if tag not in tags:tags.append(tag)
    else:
        for i in range(q):
            a=i%4;b=(a+(i//4)%3+1)%4;role=('f','r','s','r')[i//4%4]
            tag=('one',f'a{a}',role,f'a{b}')
            if tag in tags:tag=('one',f'a{a}',role,f'a{4+i%8}')
            assert tag not in tags;tags.append(tag)
    obs=[]
    for i in range(n):
        src,a,p,b=tags[i] if i<q else rng.choice(tags)
        obs.append(h.Fact(f'r{i:04d}','C',a,p,b,src))
    w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
    req=Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=Budget(max_work_units=CAP,max_edges=n,max_nodes=24,max_seeds=16,max_roles=8,max_rows=n,max_lookups=48,max_role_checks=48)
    v=extract(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb

def call(w,v,eb,cap,mode,verify):
    if __package__:return qualified_k3_support(w,v,eb,owner='owner',total_budget=cap,mode=mode)
    return _qualified_k3_support(w,v,eb,'owner',cap,mode,verify)

def main():
    assert hashlib.sha256((HERE/'KPLEX_SUPPORT_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in (103101,103107):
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
                        r=call(w,v,eb,total,mode,verify);assert r.work<=total
                        s=r.count_solve;q=r.quotient
                        if r.ok:assert q.size==expected_groups and r.graph_work==rep.work and r.verification_work==verified.work_units
                        add(factor,mode,r.search if r.ok else None,r.work,s.solver_work if s else 0,s.audit_work if s else 0,r.reason,
                            group_work=r.group_work,parity=r.parity.work if r.parity else 0,reconstruct=s.reconstruction_work if s else 0,
                            partial_groups=sum(0<c<len(g) for c,g in zip(s.counts,q.groups)) if r.ok else 0,nodes=s.nodes if s else 0,
                            reductions=s.capacity_reductions if s else 0,forces=s.saturation_steps if s else 0)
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
    (HERE/'KPLEX_SUPPORT_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
