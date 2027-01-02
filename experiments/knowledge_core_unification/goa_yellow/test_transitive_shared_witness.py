"""Actual HKB shared balanced ordered proof DAG for explicit targets."""
from dataclasses import replace
import pytest
from .test_transitive_copy_scc import hc,fixture,solve
from .benchmark_recursive_reasoning import FULL,S
from .law_catalog import caller_catalog_pin
from .transitive_copy_scc import expand_transitive_witness,verify_expanded_transitive_witness
from .transitive_shared_witness import expand_shared_transitive_witness,verify_shared_transitive_witness,certified_shared_transitive_witness


def test_exact_all_roots_nonempty_cycle_and_current_sources(hc):
    h,b=hc;w,q,laws=fixture(h,8,[(0,1),(1,2),(2,0),(2,3),(3,4),(3,5)],roles_n=4,ternary=True,extra=(('x0','h0','x6','actual-root'),('x6','p','y6','typed-a'),('y6','q','x7','typed-b')))
    a,p=solve(b,w,q,laws);assert a.complete;targets=('x7','x0','x4','x6','x1','x5','x3','x2')
    all_individual={t:expand_transitive_witness(a.result,t,total_work_units=1000000,budget=FULL) for t in targets}
    for z in all_individual.values():assert z.complete
    for method in ('dyadic','interned_balanced','merge_balanced'):
        x=expand_shared_transitive_witness(a.result,targets,total_work_units=1000000,budget=FULL,method=method);assert x.complete,x.reason
        assert tuple(t for t,_ in x.roots)==targets and not x.hkb_support_qualified and not x.execution_permitted and not x.write_permitted
        v=verify_shared_transitive_witness(b,w,laws,a.result,x,pin=p,query=q,targets=targets,budget=FULL);assert v.ok,v.reason
        assert len(x.nodes)<=sum(len(z.nodes) for z in all_individual.values())
        ranks={t:x.nodes[i].rank for t,i in x.roots};bounds={v.object:v.rank_bound for v in a.result.values}
        assert all(rank<=bounds[t] for t,rank in ranks.items())
        assert x.nodes[dict(x.roots)['x6']].kind=='observed' and x.nodes[dict(x.roots)['x0']].kind=='conditional_law'
        for n in x.nodes:
            if n.kind=='observed':assert n.receipts and all(r.version==w.version and r.scope_version==w.scope_versions[S] for r in n.receipts)
            else:assert not n.receipts and all(j<n.id for j in n.children)
        z=certified_shared_transitive_witness(b,w,p,q,laws,targets=targets,total_work_units=1000000,budget=FULL,method=method);assert z.complete and z.witness==x and z.closure==a.result
        assert not verify_shared_transitive_witness(b,w,laws,a.result,replace(x,roots=x.roots[:-1]),pin=p,query=q,targets=targets,budget=FULL).ok
        bad=replace(x,nodes=x.nodes+(replace(x.nodes[0],id=len(x.nodes)),));assert not verify_shared_transitive_witness(b,w,laws,a.result,bad,pin=p,query=q,targets=targets,budget=FULL).ok


def test_dyadic_long_tree_structural_sharing_and_rank(hc):
    h,b=hc;w,q,laws=fixture(h,72,[(i,i+1) for i in range(71)],roles_n=4,ternary=True)
    a,p=solve(b,w,q,laws);targets=tuple(v.object for v in a.result.values)
    z={m:expand_shared_transitive_witness(a.result,targets,total_work_units=1000000,method=m,budget=FULL) for m in ('dyadic','interned_balanced','merge_balanced')}
    for m,x in z.items():assert x.complete,(m,x.reason);assert verify_shared_transitive_witness(b,w,laws,a.result,x,pin=p,query=q,targets=targets,budget=FULL).ok
    assert z['dyadic'].segment_entries and z['dyadic'].work<z['interned_balanced'].work<z['merge_balanced'].work
    assert len(z['dyadic'].nodes)<len(z['interned_balanced'].nodes)
    for t,i in z['dyadic'].roots:
        assert z['dyadic'].nodes[i].rank<=next(v.rank_bound for v in a.result.values if v.object==t)


def test_current_fit_stale_and_exact_caps_no_partial(hc):
    h,b=hc;w,q,laws=fixture(h,10,[(i,i+1) for i in range(9)],roles_n=3,fit=True)
    a,p=solve(b,w,q,laws);targets=('x2','x4','x9')
    for method in ('dyadic','interned_balanced','merge_balanced'):
        x=expand_shared_transitive_witness(a.result,targets,total_work_units=1000000,budget=FULL,method=method);assert x.complete
        for cap in (0,1,x.work//2,x.work-1):
            z=expand_shared_transitive_witness(a.result,targets,total_work_units=cap,budget=FULL,method=method);assert not z.complete and not z.roots and not z.nodes and z.work<=cap
        assert expand_shared_transitive_witness(a.result,targets,total_work_units=x.work,budget=FULL,method=method).complete
        c=certified_shared_transitive_witness(b,w,p,q,laws,targets=targets,total_work_units=1000000,budget=FULL,method=method);assert c.complete
        for cap in (0,1,c.work//2,c.work-1):
            z=certified_shared_transitive_witness(b,w,p,q,laws,targets=targets,total_work_units=cap,budget=FULL,method=method);assert not z.complete and z.closure is None and z.witness is None and z.work<=cap
        assert certified_shared_transitive_witness(b,w,p,q,laws,targets=targets,total_work_units=c.work,budget=FULL,method=method).complete
        assert not verify_shared_transitive_witness(b,w,laws,a.result,replace(x,execution_permitted=0),pin=p,query=q,targets=targets,budget=FULL).ok
        n=w.revise(add=(h.Fact('external-same-scope',S,'x8','edge','x9','new-source'),));np,_=caller_catalog_pin(b,n,laws,owner=p.owner,context=S)
        assert not certified_shared_transitive_witness(b,n,np,q,laws,targets=targets,total_work_units=1000000,budget=FULL,method=method).complete
        assert not verify_shared_transitive_witness(b,n,laws,a.result,x,pin=np,query=q,targets=targets,budget=FULL).ok
    for bad in ((),('x2','x2'),('unknown',),('x0',),['x2']):
        assert not expand_shared_transitive_witness(a.result,bad,total_work_units=100000,budget=FULL,method='dyadic').complete
