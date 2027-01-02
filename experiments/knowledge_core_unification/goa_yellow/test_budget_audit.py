"""Old/new agreement, exact audit cutoffs, tampered receipts, actual HKB."""
from dataclasses import replace
from itertools import combinations
import importlib.util
import os
import random
import sys
import unittest

try:
    from .operators import (CompatibilityGraph,max_clique,max_kplex,max_quasiclique,maximal_cliques,
                            verify_search_result,verify_enumeration_result)
    from .hybrid_clique import hybrid_max_clique,verify_hybrid_result
    from .relaxed_core import relaxed_core_max,verify_relaxed_core
    from .root_certificate import root_certificate_max_clique,verify_root_certificate
    from .component_clique import component_maximal_cliques,verify_component_enumeration
    from .budget_audit import *
except ImportError:
    from operators import (CompatibilityGraph,max_clique,max_kplex,max_quasiclique,maximal_cliques,
                            verify_search_result,verify_enumeration_result)
    from hybrid_clique import hybrid_max_clique,verify_hybrid_result
    from relaxed_core import relaxed_core_max,verify_relaxed_core
    from root_certificate import root_certificate_max_clique,verify_root_certificate
    from component_clique import component_maximal_cliques,verify_component_enumeration
    from budget_audit import *


def graph_fixture(n,rng):
    ids=tuple(f"v{i}" for i in range(n));e=[];f=[]
    for p in combinations(ids,2):
        s=rng.randrange(3)
        if s==1:e.append(p)
        elif s==2:f.append(p)
    return CompatibilityGraph.from_edges(ids,e,f)


def variants(g,sb,output_limit=16):
    for coloring in (False,True):
        r=max_clique(g,sb,coloring=coloring);op=r.operator
        assert verify_search_result(g,r,operator=op,budget=sb)
        yield "clique",{},lambda cap,r=r,op=op:audit_search_result(g,r,operator=op,solver_budget=sb,audit_budget=cap)
    r=hybrid_max_clique(g,sb,policy="always_color")
    assert verify_hybrid_result(g,r,budget=sb,policy="always_color")
    yield "hybrid",{},lambda cap,r=r:audit_hybrid_result(g,r,solver_budget=sb,audit_budget=cap)
    r=root_certificate_max_clique(g,sb)
    assert verify_root_certificate(g,r,budget=sb)
    yield "root_certificate",{},lambda cap,r=r:audit_root_certificate(g,r,solver_budget=sb,audit_budget=cap)
    for param in ({"k":3},{"numerator":2,"denominator":3}):
        kplex="k" in param
        fn=max_kplex if kplex else max_quasiclique
        r=fn(g,sb,**param);op=r.operator
        assert verify_search_result(g,r,operator=op,budget=sb,**param)
        yield "kplex" if kplex else "qc",param,lambda cap,r=r,op=op,param=param:audit_search_result(
            g,r,operator=op,solver_budget=sb,audit_budget=cap,**param)
        r=relaxed_core_max(g,sb,**param)
        assert verify_relaxed_core(g,r,budget=sb,**param)
        yield "relaxed_core_kplex" if kplex else "relaxed_core_qc",param,lambda cap,r=r,param=param:audit_relaxed_core(
            g,r,solver_budget=sb,audit_budget=cap,**param)
    for degeneracy in (False,True):
        r=maximal_cliques(g,sb,degeneracy=degeneracy,output_limit=output_limit)
        assert verify_enumeration_result(g,r,budget=sb,degeneracy=degeneracy,output_limit=output_limit)
        yield "enumeration",{"output_limit":output_limit},lambda cap,r=r,degeneracy=degeneracy:audit_enumeration_result(
            g,r,solver_budget=sb,audit_budget=cap,degeneracy=degeneracy,output_limit=output_limit)
    r=component_maximal_cliques(g,sb,output_limit=output_limit)
    assert verify_component_enumeration(g,r,budget=sb,output_limit=output_limit)
    yield "component_enumeration",{"output_limit":output_limit},lambda cap,r=r:audit_component_enumeration(
        g,r,solver_budget=sb,audit_budget=cap,output_limit=output_limit)


def check(g,kind,params,call):
    reserve=worst_case_audit_reserve(g.size,kind,**params)
    receipt=call(reserve)
    assert receipt.ok,(kind,g.size,reserve,receipt)
    assert receipt.work<=reserve
    exact=call(receipt.work)
    assert exact.ok and exact.work==receipt.work and exact.independently_certified==receipt.independently_certified
    cutoff=call(receipt.work-1)
    assert cutoff.status=="budget_exhausted" and not cutoff.ok and not cutoff.independently_certified
    assert cutoff.work<=cutoff.budget
    assert call(0).status=="budget_exhausted"


class TestBudgetAudit(unittest.TestCase):
    def test_equivalence_and_exact_cutoff(self):
        rng=random.Random(920271702)
        for n in (0,1,2,6,12,24,64,128):
            for _ in range(3):
                g=graph_fixture(n,rng)
                for sb in (0,20,256,4000,20000):
                    for kind,params,call in variants(g,sb):
                        check(g,kind,params,call)

    def test_worst_case_dense_and_unknown(self):
        # Direct valid finite receipts isolate worst-case audit shape rather
        # than spend search budget manufacturing every missing pair.
        for n in (64,128,512):
            ids=tuple(f"v{i}" for i in range(n))
            pairs=tuple(combinations(ids,2))
            complete=CompatibilityGraph.from_edges(ids,pairs)
            r=SearchResult("max_clique_color",ids,"complete",0,0,n)
            check(complete,"clique",{},lambda cap:audit_search_result(complete,r,
                operator="max_clique_color",solver_budget=0,audit_budget=cap))
            # Every pair is unresolved and allowed only because k=n.
            unknown=CompatibilityGraph.from_edges(ids,())
            r=SearchResult("max_kplex",ids,"complete",0,0,n,pairs,"hypothesis")
            check(unknown,"kplex",{"k":n},lambda cap:audit_search_result(unknown,r,
                operator="max_kplex",solver_budget=0,audit_budget=cap,k=n))
    def test_search_tamper(self):
        g=CompatibilityGraph.from_edges(("a","b","c","d"),
                         [("a","c"),("b","c"),("c","d")],[("a","d")])
        r=max_kplex(g,100000,k=2)
        assert audit_search_result(g,r,operator="max_kplex",solver_budget=100000,
                                  audit_budget=10000,k=2).ok
        bads=(replace(r,operator="max_clique_color"),replace(r,work=100001),
              replace(r,budget=100001),replace(r,upper_bound=0),replace(r,status="fact"),
              replace(r,epistemic_kind="fact"),replace(r,witness=("a","d")),
              replace(r,witness=("c","c")),replace(r,witness=("b","a")),
              replace(r,missing_pairs=()),replace(r,missing_pairs=(("x","y"),)))
        for b in bads:
            assert not verify_search_result(g,b,operator="max_kplex",budget=100000,k=2)
            receipt=audit_search_result(g,b,operator="max_kplex",solver_budget=100000,
                                        audit_budget=10000,k=2)
            assert receipt.status=="refused" and not receipt.ok,b
        q=relaxed_core_max(g,100000,k=2)
        for changed in (replace(q,parameter=(3,)),replace(q,seed_work=q.search.work+1),
                        replace(q,mode="seeded")):
            assert audit_relaxed_core(g,changed,solver_budget=100000,audit_budget=10000,k=2).status=="refused"

    def test_enum_tamper(self):
        g=CompatibilityGraph.from_edges(("a","b","c"),[("a","b")])
        r=maximal_cliques(g,100000,degeneracy=False,output_limit=2)
        for bad in (replace(r,witnesses=(("a",),)),
                    replace(r,witnesses=(("a","b"),("a","b"))),
                    replace(r,witnesses=(("a","c"),)),
                    replace(r,status="output_limit",witnesses=(("c",),))):
            a=audit_enumeration_result(g,bad,solver_budget=100000,audit_budget=10000,
                                        degeneracy=False,output_limit=2)
            assert a.status=="refused"
        c=component_maximal_cliques(g,100000,output_limit=2)
        assert audit_component_enumeration(g,replace(c,components=(("a",),("b",),("c",))),
                       solver_budget=100000,audit_budget=10000,output_limit=2).status=="refused"

    def test_root_tamper(self):
        g=CompatibilityGraph.from_edges(("a","b","c","d"),
                           [("a","b"),("b","c"),("a","c"),("a","d")])
        r=root_certificate_max_clique(g,100000)
        a=audit_root_certificate(g,r,solver_budget=100000,audit_budget=10000)
        assert a.ok and a.independently_certified
        for bad in (replace(r,independent_upper=2),
                    replace(r,proof=replace(r.proof,elimination_rounds=(g.all_vertices,))),
                    replace(r,proof=replace(r.proof,floor=0)),
                    replace(r,proof=replace(r.proof,color_order=(0,1,2),color_bounds=(1,1,1))),
                    replace(r,proof=replace(r.proof,active_groups=((1,2),)))):
            assert audit_root_certificate(g,bad,solver_budget=100000,audit_budget=10000).status=="refused"

    def test_lazy_root_group(self):
        rng=random.Random(91821)
        used=None
        for _ in range(200):
            n=9;ids=tuple(f"v{i}" for i in range(n))
            groups=tuple(tuple((ids[i],) for i in range(s,s+3)) for s in (0,3,6))
            edges=[];forbidden=[]
            for i,j in combinations(range(n),2):
                if i//3==j//3:forbidden.append((ids[i],ids[j]))
                elif rng.random()<.75:edges.append((ids[i],ids[j]))
            order=list(ids);rng.shuffle(order)
            g=CompatibilityGraph.from_edges(order,edges,forbidden)
            r=root_certificate_max_clique(g,100000,groups=groups,lazy_groups=True)
            if r.group_used:used=(g,r,groups,edges,forbidden);break
        assert used is not None
        g,r,groups,edges,forbidden=used
        call=lambda cap:audit_root_certificate(g,r,solver_budget=100000,audit_budget=cap,
                                              groups=groups,lazy_groups=True)
        check(g,"root_certificate",{"lazy_groups":True},call)
        assert call(10000).independently_certified
        active=r.proof.active_groups[0]
        u=(active[0]&-active[0]).bit_length()-1;v=(active[1]&-active[1]).bit_length()-1
        target=frozenset((g.ids[u],g.ids[v]))
        bad=CompatibilityGraph.from_edges(g.ids,edges,[x for x in forbidden if frozenset(x)!=target])
        assert audit_root_certificate(bad,r,solver_budget=100000,audit_budget=10000,
                     groups=groups,lazy_groups=True).status=="refused"
        assert audit_root_certificate(g,r,solver_budget=100000,audit_budget=10000,
                     groups=groups+(groups[0],),lazy_groups=True).status=="refused"

    @unittest.skipUnless(os.environ.get("GOA_HKB_CORE_PATH"),"pinned actual HKB core required")
    def test_pinned_hkb(self):
        try:
            from .fact_compatibility import fact_graph
        except (ImportError,ValueError):
            pkg=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
            if not pkg:self.skipTest("FactGraph package not supplied")
            sys.path.insert(0,pkg)
            from test_pkg.fact_compatibility import fact_graph
        spec=importlib.util.spec_from_file_location("goa_budget_audit_hkb",os.environ["GOA_HKB_CORE_PATH"])
        hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
        spec.loader.exec_module(hkb)
        entities={"p":"person","x":"city","y":"city","r":"region"}
        roles=(hkb.Role("born","person","city",True),hkb.Role("region","city","region",True))
        facts=tuple(hkb.Fact(k,"C",s,rel,o,src) for k,s,rel,o,src in (
          ("a","p","born","x","s1"),("b","p","born","x","s2"),
          ("c","p","born","y","s3"),("d","x","region","r","s1"),
          ("e","y","region","r","s3"),("f","x","region","r","s4")))
        world=hkb.Map(entities,roles,facts);version=world.version
        actual=fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],
                          keys=[f.key for f in facts],budget=21)
        graph=CompatibilityGraph(actual.graph.ids,actual.graph.rows,actual.graph.forbidden)
        for sb in (0,32,128,100000):
            for kind,param,call in variants(graph,sb):
                check(graph,kind,param,call)
        assert world.version==version


if __name__=="__main__":
    unittest.main()
