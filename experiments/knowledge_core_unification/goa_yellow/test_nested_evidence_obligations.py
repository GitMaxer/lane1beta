"""Actual HKB nested evidence obligations and exhaustive independent oracle."""
from collections import Counter
from dataclasses import replace
import os
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .proofs import Query
from .nested_source_fused import qualify_nested_sources_once
from .nested_evidence_obligations import (Proposition,plan_nested_evidence,
                                         ObligationBudget)
from .test_nested_source_independence import fixture


def oracle_plans(w,laws,q,exclusions=(),pairwise=False):
    """Independent exhaustive proof-tree alternatives, no masks/dominance memo."""
    by={}
    for l in laws:by.setdefault(l.head,[]).append(l)
    def observed(x,p):
        rows=w.lookup("scope",x,p);spec=w.schema[p]
        if spec.functional and len({f.obj for f in rows})>1:raise ValueError("actual_conflict")
        found={};out=[]
        for f in rows:found.setdefault(f.obj,set()).add(f.source)
        for obj,groups in found.items():
            c=Proposition(x,p,obj)
            for g in groups:out.append((obj,(g,),frozenset(),(),False,False))
            # Independently reverify existing actual proposition, no new value.
            out.append((obj,(),frozenset(),(c,),False,False))
        return out
    def resolve(x,p):
        out=observed(x,p)
        for law in by.get(p,()):
            fit=frozenset(law.sources);rv=any(s=="scope" for s,_ in law.fit_versions)
            if law.guard is None:fr=[(x,(),fit,(),rv,True)]
            else:fr=[(x,a,fit,r,rv,True) for y,a,_,r,_,_ in observed(x,law.guard[0]) if y==law.guard[1]]
            for role in law.path:
                nxt=[]
                for entity,a,f,r,v,_ in fr:
                    for obj,b,z,s,u,_ in resolve(entity,role):
                        nxt.append((obj,a+b,f|z,r+s,v or u,True))
                fr=nxt
                if not fr:break
            out.extend(fr)
        if w.schema[p].functional and len({obj for obj,*_ in out})>1:raise ValueError("actual_conditional_conflict")
        return out
    catalog_rv=any(s=="scope" for l in laws for s,_ in l.fit_versions)
    paths=resolve(q.subject,q.predicate);head={(f.obj,f.source) for f in w.lookup("scope",q.subject,q.predicate)}
    known={x[0] for x in paths};excluded=set(exclusions);result={};supported=set()
    def repair_candidates(obj,g):
        allr={}
        for y,actual,fit,rep,rv,cond in paths:
            leaf=set(actual)
            if not cond or obj!=y or leaf&fit or (leaf|fit)&excluded or (g is not None and g in leaf|fit):continue
            if pairwise and len(leaf)!=len(actual):continue
            count=Counter(rep)
            if not pairwise:count={c:1 for c in count}
            key=tuple(sorted(count.items()))
            allr[key]=min(allr.get(key,True),rv or catalog_rv)
        minimal={}
        for key,rv in allr.items():
            d=dict(key)
            if not any(other!=key and all(d.get(c,0)>=n for c,n in other) for other in allr):
                minimal[key]=rv
        return minimal
    for obj,g in head:
        if g in excluded:result[obj,"existing_head_group",g]=("caller_excluded",{});continue
        plans=repair_candidates(obj,g)
        if () in plans:
            result[obj,"existing_head_group",g]=("already_independent",{});supported.add(obj)
        else:result[obj,"existing_head_group",g]=("repair_alternatives" if plans else "no_current_compatible_conditional_plan",plans)
    for obj in known:
        if obj in supported:result[obj,"new_head_observation",None]=("value_already_independent",{});continue
        plans=repair_candidates(obj,None)
        result[obj,"new_head_observation",None]=("repair_alternatives" if plans else "no_current_compatible_conditional_plan",plans)
    return result


def normalized(result):
    out={}
    for r in result.routes:
        plans={}
        for p in r.alternatives:
            key=tuple(sorted((x.proposition,x.observation_count) for x in p.requirements
                             if x.kind=="independently_reobserve_premise"))
            plans[key]=p.requires_fit_revalidation
        out[r.object,r.mode,r.head_group]=(r.status,plans)
    return out


class ActualNestedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.b=bind_hkb_read(cls.c.read)
    def args(self,w,laws):
        p=caller_catalog_pin(self.b,w,laws,owner="owner",context="scope")[0]
        cat=issue_law_catalog(self.b,w,laws,p).catalog
        return dict(binding=self.b,catalog=cat,pin=p,laws=laws)
    def plan(self,w,laws,q,cap=1000000,**kw):
        return plan_nested_evidence(w,q,total_work_units=cap,**self.args(w,laws),**kw)
    def separate_fit(self,w,laws):
        w=w.revise(add=(self.c.Fact("fit-row","fit","a","r","b","fit-data"),))
        return w,tuple(replace(l,fit_versions=(("fit",w.scope_versions["fit"]),)) for l in laws)
    def external_check(self,w,laws,q,route,plan,pairwise=False,exclude=()):
        """Synthetic external evidence fixture, not planner action."""
        rows=[];head_source=None;j=0
        for req in plan.requirements:
            for _ in range(req.observation_count):
                g=f"externally-verified-group-{j}"
                self.assertNotIn(g,plan.fresh_groups_distinct_from)
                c=req.proposition
                rows.append(self.c.Fact(f"external-row-{j}","scope",c.subject,c.predicate,c.object,g))
                if req.kind!="independently_reobserve_premise":head_source=g
                j+=1
        new=w.revise(add=tuple(rows))
        r=qualify_nested_sources_once(new,q,total_work_units=1000000,
                      caller_exclusions=exclude,pairwise_distinct_leaves=pairwise,**self.args(new,laws))
        if plan.requires_fit_revalidation:
            self.assertFalse(r.complete_negative_diagnostics);return
        self.assertTrue(r.complete_negative_diagnostics)
        target=route.head_group if route.mode=="existing_head_group" else head_source
        reported={(c.object,c.head_group):c.status for c in r.diagnostic.candidates}
        self.assertEqual(reported[route.object,target],"independent_conditional")
    def test_sibling_fit_global_repairs_and_fresh_head_routes(self):
        w,laws,q=fixture(self.c,safe=False)
        r=self.plan(w,laws,q)
        self.assertTrue(r.complete_frontier)
        self.assertEqual(normalized(r),oracle_plans(w,laws,q))
        existing=next(x for x in r.routes if x.head_group=="fit-outer")
        self.assertEqual(existing.status,"no_current_compatible_conditional_plan")
        new=next(x for x in r.routes if x.mode=="new_head_observation")
        self.assertGreaterEqual(new.minimum_external_observations,2)
        self.assertTrue(all(p.requires_fit_revalidation for p in new.alternatives))
        self.assertTrue(all(x.current_edge_ids for p in new.alternatives for x in p.requirements))
        self.assertFalse(r.execution_permitted)
        self.assertFalse(r.write_permitted)
    def test_synthetic_external_observations_actual_utility_and_fit_scope(self):
        w,laws,q=fixture(self.c,safe=False)
        stable,laws_stable=self.separate_fit(w,laws)
        r=self.plan(stable,laws_stable,q)
        self.assertTrue(r.complete_frontier)
        self.assertEqual(normalized(r),oracle_plans(stable,laws_stable,q))
        for route in r.routes:
            for p in route.alternatives:
                self.assertFalse(p.requires_fit_revalidation)
                self.external_check(stable,laws_stable,q,route,p)
        stale=self.plan(w,laws,q)
        route=next(x for x in stale.routes if x.alternatives);p=route.alternatives[0]
        self.assertTrue(p.requires_fit_revalidation)
        self.external_check(w,laws,q,route,p)
    def test_pairwise_repeated_same_proposition_multiset(self):
        c=self.c
        w=c.Map({"a":"N"},(c.Role("h","N","N",True),c.Role("r","N","N",True)),(
            c.Fact("head","scope","a","h","a","head"),
            c.Fact("body","scope","a","r","a","fit"),
            c.Fact("fit-observation","fit","a","r","a","fit-training")))
        laws=(c.Law("repeat",("r","r"),"h",sources=("fit",),
                    fit_versions=(("fit",w.scope_versions["fit"]),)),)
        q=Query("a","h")
        for pair in (False,True):
            r=self.plan(w,laws,q,pairwise_distinct_leaves=pair)
            self.assertTrue(r.complete_frontier)
            self.assertEqual(normalized(r),oracle_plans(w,laws,q,pairwise=pair))
            route=next(x for x in r.routes if x.head_group=="head")
            self.assertEqual(route.minimum_external_observations,2 if pair else 1)
            p=route.alternatives[0];self.assertEqual(p.requirements[0].observation_count,2 if pair else 1)
            self.external_check(w,laws,q,route,p,pairwise=pair)
    def test_unknown_questions_no_value_hypothesis(self):
        c=self.c
        w=c.Map({x:"N" for x in "abc"},tuple(c.Role(p,"N","N",True) for p in ("h","r","s")),(
            c.Fact("r","scope","a","r","b","src"),))
        laws=(c.Law("law",("r","s"),"h"),)
        r=self.plan(w,laws,Query("a","h"))
        self.assertTrue(r.complete_frontier)
        self.assertEqual(r.status,"unknown_questions_only")
        self.assertEqual(r.routes,())
        self.assertEqual(r.nodes,())
        self.assertIn(("b","s"),{(q.subject,q.predicate) for q in r.questions})
        self.assertTrue(all(q.object is None and q.target_type=="N" for q in r.questions))
    def test_unobserved_known_conditional_head_external_question(self):
        w,laws,q=fixture(self.c,safe=True)
        w=w.revise(retract=tuple(f.key for f in w.facts if f.role=="h"))
        w,laws=self.separate_fit(w,laws)
        r=self.plan(w,laws,q)
        self.assertTrue(r.complete_frontier)
        route=next(x for x in r.routes if x.mode=="new_head_observation")
        p=route.alternatives[0]
        head=next(x for x in p.requirements if x.kind=="verify_conditional_head_observation")
        self.assertEqual(head.proposition,Proposition("a","h","d"))
        self.assertEqual(head.current_edge_ids,())
        self.assertEqual(head.epistemic_status,"conditional_target_not_observation")
        self.external_check(w,laws,q,route,p)
    def test_all_inclusion_minimal_or_alternatives_and_shared_repeated(self):
        c=self.c
        w=c.Map({x:"N" for x in "abc"},tuple(c.Role(p,"N","N",True) for p in ("h","r","s")),(
            c.Fact("h","scope","a","h","b","head"),
            c.Fact("r","scope","a","r","b","fit-r"),
            c.Fact("s","scope","a","s","b","fit-s")))
        laws=(c.Law("Lr",("r",),"h",sources=("fit-r",)),c.Law("Ls",("s",),"h",sources=("fit-s",)))
        q=Query("a","h")
        a=self.plan(w,laws,q);b=self.plan(w,laws,q,mode="repeated_frontier")
        self.assertTrue(a.complete_frontier and b.complete_frontier)
        self.assertEqual(normalized(a),normalized(b))
        self.assertEqual(normalized(a),oracle_plans(w,laws,q))
        existing=next(x for x in a.routes if x.head_group=="head")
        self.assertEqual(len(existing.alternatives),2)
        self.assertEqual(existing.minimum_external_observations,1)
    def test_conflict_and_stale_refuse_before_questions_or_plans(self):
        for kind in ("head_conflict","body_conflict"):
            w,laws,q=fixture(self.c,**{kind:True});r=self.plan(w,laws,q)
            self.assertEqual(r.status,"conflict")
            self.assertEqual(r.questions,());self.assertEqual(r.routes,())
        w,laws,q=fixture(self.c);args=self.args(w,laws);new=w.revise(retract=("head-0",))
        r=plan_nested_evidence(new,q,total_work_units=1000000,**args)
        self.assertFalse(r.complete_frontier);self.assertEqual(r.routes,())
    def test_exact_pooled_work_and_caller_exclusions(self):
        w,laws,q=fixture(self.c,safe=False)
        full=self.plan(w,laws,q,caller_exclusions=("head2",))
        self.assertTrue(full.complete_frontier)
        self.assertEqual(normalized(full),oracle_plans(w,laws,q,("head2",)))
        for cap in range(0,full.work_units,17):
            r=self.plan(w,laws,q,cap=cap,caller_exclusions=("head2",))
            self.assertLessEqual(r.work_units,cap)
            self.assertFalse(r.complete_frontier)
            self.assertEqual(r.routes,());self.assertEqual(r.questions,())
        self.assertTrue(self.plan(w,laws,q,cap=full.work_units,caller_exclusions=("head2",)).complete_frontier)
        limited=self.plan(w,laws,q,obligation_budget=ObligationBudget(max_claims=1))
        self.assertFalse(limited.complete_frontier);self.assertEqual(limited.routes,())

    def test_inactive_competing_law_fit_pin_still_requires_external_revalidation(self):
        c=self.c
        w=c.Map({x:"N" for x in "abcde"},tuple(c.Role(p,"N","N",True) for p in ("h","r","s","g")),(
            c.Fact("h","scope","a","h","b","head"),
            c.Fact("r","scope","a","r","b","fit-used"),
            c.Fact("s","scope","a","s","b","other"),
            c.Fact("guard","scope","a","g","e","observed"),
            c.Fact("fit","fit","a","r","b","training")))
        laws=(c.Law("usable",("r",),"h",sources=("fit-used",),fit_versions=(("fit",w.scope_versions["fit"]),)),
              c.Law("inactive-competitor",("s",),"h",("g","d"),(),(("scope",w.scope_versions["scope"]),)))
        q=Query("a","h");r=self.plan(w,laws,q)
        self.assertTrue(r.complete_frontier)
        route=next(x for x in r.routes if x.alternatives);p=route.alternatives[0]
        self.assertTrue(p.requires_fit_revalidation)
        # Chosen proof law pinned an unaffected scope, but complete reachable
        # competing declaration set has stale fit pin after external revision.
        self.external_check(w,laws,q,route,p)

    def test_projected_frontier_exact_full_provenance_and_independent_closure(self):
        w,laws,q=fixture(self.c,safe=False,nheads=8)
        w=w.revise(add=tuple(self.c.Fact(f"extra-{p}-{j}","scope",x,p,y,f"irrelevant-{p}-{j}")
                    for p,x,y in (("r","a","b"),("u","c","d"),("g","a","e"))
                    for j in range(3)))
        w,laws=self.separate_fit(w,laws)
        truth=oracle_plans(w,laws,q,("head2",))
        results=[]
        for mode in ("projected_shared_frontier","projected_repeated_frontier","shared_frontier","repeated_frontier"):
            r=self.plan(w,laws,q,mode=mode,verify_frontier=True,caller_exclusions=("head2",))
            self.assertTrue(r.complete_frontier)
            self.assertTrue(r.frontier_independently_verified)
            self.assertGreater(r.frontier_verification_work,0)
            self.assertEqual(normalized(r),truth)
            results.append(r)
        a=results[0]
        self.assertTrue(any(g.startswith("irrelevant-") for route in a.routes for p in route.alternatives
                            for g in p.actual_leaf_groups))
        for route in a.routes:
            if route.alternatives:
                self.external_check(w,laws,q,route,route.alternatives[0],exclude=("head2",))
                break

    def test_projected_pairwise_ineligible_and_full_identity_verifier(self):
        w,laws,q=fixture(self.c,safe=False)
        r=self.plan(w,laws,q,mode="projected_shared_frontier",pairwise_distinct_leaves=True)
        self.assertFalse(r.complete_frontier)
        self.assertEqual(r.reason,"projected_obligation_pairwise_ineligible")
        r=self.plan(w,laws,q,mode="shared_frontier",pairwise_distinct_leaves=True,verify_frontier=True)
        self.assertTrue(r.complete_frontier)
        self.assertTrue(r.frontier_independently_verified)
        self.assertEqual(normalized(r),oracle_plans(w,laws,q,pairwise=True))

    def test_independent_minimal_frontier_rejects_omitted_alternative(self):
        from .nested_evidence_frontier_verify import verify_evidence_frontier
        c=self.c
        w=c.Map({x:"N" for x in "abc"},tuple(c.Role(p,"N","N",True) for p in ("h","r","s")),(
            c.Fact("h","scope","a","h","b","head"),
            c.Fact("r","scope","a","r","b","fit-r"),
            c.Fact("s","scope","a","s","b","fit-s")))
        laws=(c.Law("Lr",("r",),"h",sources=("fit-r",)),c.Law("Ls",("s",),"h",sources=("fit-s",)))
        q=Query("a","h");r=self.plan(w,laws,q,mode="projected_shared_frontier")
        self.assertTrue(r.frontier_independently_verified)
        local=r.source.diagnostic.base.read.nested
        route=next(x for x in r.routes if x.head_group=="head")
        self.assertEqual(len(route.alternatives),2)
        tamper=tuple(replace(x,alternatives=x.alternatives[:-1]) if x==route else x for x in r.routes)
        v=verify_evidence_frontier(local,laws,r.source.diagnostic,tamper,(),False,ObligationBudget(),1000000)
        self.assertFalse(v.ok)
        self.assertEqual(v.reason,"independent_minimal_repair_frontier_mismatch")
        self.assertTrue(verify_evidence_frontier(local,laws,r.source.diagnostic,r.routes,(),False,ObligationBudget(),1000000).ok)

    def test_projected_total_cap_includes_independent_frontier(self):
        w,laws,q=fixture(self.c,safe=False)
        full=self.plan(w,laws,q,mode="projected_shared_frontier")
        self.assertTrue(full.frontier_independently_verified)
        for cap in range(0,full.work_units,23):
            r=self.plan(w,laws,q,cap=cap,mode="projected_shared_frontier")
            self.assertLessEqual(r.work_units,cap)
            self.assertFalse(r.complete_frontier);self.assertEqual(r.routes,())
        self.assertTrue(self.plan(w,laws,q,cap=full.work_units,mode="projected_shared_frontier").frontier_independently_verified)
