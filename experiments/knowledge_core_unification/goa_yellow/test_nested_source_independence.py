"""Actual HKB nested source independence and counterexample witnesses."""
from dataclasses import replace
from itertools import product
import os
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .proofs import Query
from .nested_source_independence import (IndependenceBudget,qualify_nested_sources,
                                         verify_source_witnesses,verify_source_diagnostic_current)


def fixture(c,*,safe=True,duplicate=True,pair_repeat=False,head_conflict=False,body_conflict=False,
            guard_alt=True,nheads=3):
    entities={x:"N" for x in "abcdefg"}
    roles=tuple(c.Role(x,"N","N",True) for x in ("h","m","t","r","s","u","g"))
    facts=[]
    def f(key,x,p,y,g):facts.append(c.Fact(key,"scope",x,p,y,g))
    for j in range(nheads):
        g=("head1","head2","fit-outer")[j] if j<3 else "head"+str(j+1)
        f("head-"+str(j),"a","h","d",g)
    if duplicate:f("head-duplicate","a","h","d","head1")
    f("r1","a","r","b","head1")
    if safe:f("r2","a","r","b","r-safe")
    f("s1","b","s","c","fit-sibling")
    if safe:f("s2","b","s","c","r-safe" if pair_repeat else "s-safe")
    f("u1","c","u","d","r-safe" if pair_repeat else "u-safe")
    f("g1","a","g","e","head2")
    if guard_alt:f("g2","a","g","e","guard-safe")
    if head_conflict:f("head-conflict","a","h","f","head1")
    if body_conflict:f("r-conflict","a","r","f","r-safe")
    w=c.Map(entities,roles,tuple(facts))
    p=(("scope",w.scope_versions["scope"]),)
    laws=(c.Law("outer",("m","t"),"h",sources=("fit-outer",),fit_versions=p),
          c.Law("inner",("r","s"),"m",("g","e"),("fit-inner",),p),
          c.Law("sibling",("u",),"t",sources=("fit-sibling",),fit_versions=p))
    return w,laws,Query("a","h")


def oracle(w,laws,q,exclusions=(),pairwise=False):
    """Exhaustive small proof-tree enumeration; sets only, no mask/dominance.

    Actual observed functional conflicts are handled independently before
    source filtering. Each law contributes its fit groups globally; each
    child combination contributes actual observed leaf groups. No source count
    from duplicated rows is promoted to independent groups.
    """
    by={}
    for l in laws:by.setdefault(l.head,[]).append(l)
    def walk(x,p):
        role=w.schema[p];rows=w.lookup("scope",x,p)
        if role.functional and len({f.obj for f in rows})>1:raise ValueError("actual_conflict")
        out=[(f.obj,(f.source,),frozenset(),False) for f in rows]
        for l in by.get(p,()):
            if l.guard:
                gp,gv=l.guard;guards=w.lookup("scope",x,gp)
                if len({g.obj for g in guards})>1:raise ValueError("actual_guard_conflict")
                starts=[(x,(g.source,),frozenset(l.sources)) for g in guards if g.obj==gv]
            else:starts=[(x,(),frozenset(l.sources))]
            for child in l.path:
                nxt=[]
                for entity,leaves,fit in starts:
                    for obj,a,z,_ in walk(entity,child):
                        nxt.append((obj,leaves+a,fit|z))
                starts=nxt
                if not starts:break
            out.extend((obj,a,z,True) for obj,a,z in starts)
        if role.functional and len({obj for obj,_,_,_ in out})>1:raise ValueError("actual_conditional_conflict")
        return out
    paths=walk(q.subject,q.predicate)
    head={(f.obj,f.source) for f in w.lookup("scope",q.subject,q.predicate)}
    excluded=set(exclusions);result={}
    for obj,g in head:
        if g in excluded:result[obj,g]="excluded_head_group";continue
        ok=False
        for y,leaves,fit,cond in paths:
            leaf=set(leaves)
            if (y==obj and cond and g not in leaf|fit and not leaf&fit and
                    not (leaf|fit)&excluded and (not pairwise or len(leaf)==len(leaves))):
                ok=True;break
        result[obj,g]="independent_conditional" if ok else "no_independent_derivation"
    return result


class ActualNestedSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.b=bind_hkb_read(cls.c.read)
    def qualify(self,w,laws,q,**kw):
        pin=caller_catalog_pin(self.b,w,laws,owner="owner",context="scope")[0]
        cat=issue_law_catalog(self.b,w,laws,pin).catalog
        total=kw.pop("total_work_units",100000)
        return qualify_nested_sources(w,q,binding=self.b,catalog=cat,pin=pin,laws=laws,total_work_units=total,**kw)
    def test_exact_complete_head_groups_and_cross_sibling_fit(self):
        w,laws,q=fixture(self.c)
        out=self.qualify(w,laws,q)
        self.assertTrue(out.support_complete)
        expected=oracle(w,laws,q)
        self.assertEqual({(v.object,v.head_group):v.status for v in out.candidates},expected)
        self.assertEqual(len(out.candidates),3) # duplicate head group counted once
        self.assertEqual(sum(v.status=="independent_conditional" for v in out.candidates),2)
        for v in out.candidates:
            if v.root_node is not None:
                self.assertEqual(set(v.selected_fit_groups),{"fit-inner","fit-outer","fit-sibling"})
                self.assertFalse(set(v.leaf_groups)&set(v.selected_fit_groups))
                self.assertNotIn(v.head_group,set(v.leaf_groups)|set(v.selected_fit_groups))
        self.assertFalse(out.hkb_support_qualified)
        self.assertFalse(out.execution_permitted)
    def test_sibling_fit_overlap_refuses_locally_valid_proof(self):
        w,laws,q=fixture(self.c,safe=False)
        r=self.qualify(w,laws,q)
        self.assertTrue(r.support_complete)
        self.assertEqual({(v.object,v.head_group):v.status for v in r.candidates},oracle(w,laws,q))
        self.assertFalse(any(v.root_node is not None for v in r.candidates))
        self.assertEqual(r.base.status,"fact") # unfiltered support not equivalent
    def test_pairwise_stricter_than_default_and_explicit_exclusions(self):
        w,laws,q=fixture(self.c,pair_repeat=True)
        for pair in (False,True):
            for mode in ("shared_masks","scalar"):
                r=self.qualify(w,laws,q,mode=mode,pairwise_distinct_leaves=pair,
                               caller_exclusions=("head2",))
                self.assertTrue(r.support_complete)
                self.assertEqual({(v.object,v.head_group):v.status for v in r.candidates},
                                 oracle(w,laws,q,("head2",),pair))
        normal=self.qualify(w,laws,q)
        strict=self.qualify(w,laws,q,pairwise_distinct_leaves=True)
        self.assertGreater(sum(v.root_node is not None for v in normal.candidates),
                           sum(v.root_node is not None for v in strict.candidates))
    def test_conflicts_cannot_be_masked(self):
        for which in ("head_conflict","body_conflict"):
            w,laws,q=fixture(self.c,**{which:True})
            r=self.qualify(w,laws,q,caller_exclusions=("head1","r-safe"))
            self.assertFalse(r.support_complete)
            self.assertEqual(r.candidates,())
            self.assertEqual(r.base.read.nested.status,"refused")
            self.assertTrue(r.base.read.nested.conflicts)
    def test_guard_group_exclusion_and_alternative(self):
        w,laws,q=fixture(self.c,guard_alt=False)
        r=self.qualify(w,laws,q)
        self.assertTrue(r.support_complete)
        got={(v.object,v.head_group):v.status for v in r.candidates}
        self.assertEqual(got["d","head2"],"no_independent_derivation")
        self.assertEqual(got,oracle(w,laws,q))
    def test_independent_witness_rejects_tamper(self):
        w,laws,q=fixture(self.c);r=self.qualify(w,laws,q)
        base=r.base.read.nested
        def v(cs,nodes):return verify_source_witnesses(base.view,laws,base,cs,nodes,max_work_units=100000)
        self.assertTrue(v(r.candidates,r.nodes).ok)
        good=next(x for x in r.candidates if x.root_node is not None)
        bad=replace(good,head_group="forged")
        cs=tuple(bad if x==good else x for x in r.candidates)
        self.assertFalse(v(cs,r.nodes).ok)
        self.assertFalse(v(r.candidates[:-1],r.nodes).ok)
        bad=replace(good,selected_fit_groups=())
        self.assertFalse(v(tuple(bad if x==good else x for x in r.candidates),r.nodes).ok)
        n=next(n for n in r.nodes if n.kind=="conditional" and n.guard_edge_id is not None)
        self.assertFalse(v(r.candidates,tuple(replace(x,guard_edge_id="forged") if x==n else x for x in r.nodes)).ok)
        self.assertFalse(v(r.candidates,tuple(replace(x,children=tuple(reversed(x.children))) if x.id==good.root_node else x for x in r.nodes)).ok)
    def test_total_work_exact_boundary_and_atomic_result(self):
        w,laws,q=fixture(self.c);r=self.qualify(w,laws,q)
        self.assertTrue(r.support_complete)
        for cap in range(0,r.work_units,17):
            x=self.qualify(w,laws,q,total_work_units=cap)
            self.assertLessEqual(x.work_units,cap)
            self.assertFalse(x.support_complete)
            self.assertEqual(x.candidates,())
        exact=self.qualify(w,laws,q,total_work_units=r.work_units)
        self.assertTrue(exact.support_complete)
        limited=self.qualify(w,laws,q,independence_budget=IndependenceBudget(max_groups=1))
        self.assertFalse(limited.support_complete);self.assertEqual(limited.candidates,())
    def test_observed_only_no_conditional_and_unobserved_derived(self):
        w,laws,q=fixture(self.c)
        r=self.qualify(w,(),q)
        self.assertTrue(r.support_complete)
        self.assertTrue(all(c.status=="no_independent_derivation" for c in r.candidates))
        w=w.revise(retract=tuple(f.key for f in w.facts if f.role=="h"))
        laws=tuple(replace(l,fit_versions=(("scope",w.scope_versions["scope"]),)) for l in laws)
        r=self.qualify(w,laws,q)
        self.assertTrue(r.support_complete)
        self.assertEqual(r.candidates,())
        self.assertEqual(r.unobserved_conditional_values,("d",))

    def test_fixed_common_fit_specialization_equivalence_and_ineligible(self):
        w,laws,q=fixture(self.c,nheads=8)
        fixed=tuple(replace(l,sources=("fit-common",)) for l in laws)
        truth=oracle(w,fixed,q,("head2",))
        for mode in ("fixed_fit_masks","fixed_scalar","shared_masks","scalar"):
            r=self.qualify(w,fixed,q,mode=mode,caller_exclusions=("head2",))
            self.assertTrue(r.support_complete)
            self.assertEqual({(v.object,v.head_group):v.status for v in r.candidates},truth)
        bad=self.qualify(w,laws,q,mode="fixed_fit_masks")
        self.assertFalse(bad.support_complete)
        self.assertEqual(bad.reason,"fixed_fit_specialization_ineligible")
        bad=self.qualify(w,fixed,q,mode="fixed_fit_masks",pairwise_distinct_leaves=True)
        self.assertFalse(bad.support_complete)
        self.assertEqual(bad.reason,"fixed_fit_pairwise_ineligible")
        excluded=self.qualify(w,fixed,q,mode="fixed_fit_masks",caller_exclusions=("fit-common",))
        self.assertTrue(excluded.support_complete)
        self.assertFalse(any(c.root_node is not None for c in excluded.candidates))

    def test_fixed_masks_more_than_word_width_and_fit_head_hit(self):
        w,laws,q=fixture(self.c,nheads=70)
        fixed=tuple(replace(l,sources=("head70",)) for l in laws)
        truth=oracle(w,fixed,q)
        for mode in ("fixed_fit_masks","fixed_scalar"):
            r=self.qualify(w,fixed,q,mode=mode,total_work_units=1000000)
            self.assertTrue(r.support_complete)
            self.assertEqual({(v.object,v.head_group):v.status for v in r.candidates},truth)
            self.assertEqual(next(v.status for v in r.candidates if v.head_group=="head70"),"no_independent_derivation")

    def test_external_scalar_replay_rejects_false_negative_and_stale(self):
        w,laws,q=fixture(self.c);r=self.qualify(w,laws,q)
        pin=caller_catalog_pin(self.b,w,laws,owner="owner",context="scope")[0]
        cat=issue_law_catalog(self.b,w,laws,pin).catalog
        def v(result,cap=100000):
            return verify_source_diagnostic_current(w,q,result,binding=self.b,catalog=cat,pin=pin,laws=laws,total_work_units=cap)
        self.assertTrue(v(r).ok)
        # Replacing a positive with a false negative could evade a positive-
        # witness-only validator after pruning nodes. Full scalar replay rejects.
        target=next(c for c in r.candidates if c.root_node is not None)
        bad=replace(target,status="no_independent_derivation",root_node=None,leaf_groups=(),selected_fit_groups=())
        forged=replace(r,candidates=tuple(bad if c==target else c for c in r.candidates))
        self.assertFalse(v(forged).ok)
        self.assertFalse(v(r,cap=1).ok)
        w2=w.revise(retract=("head-0",))
        p2=caller_catalog_pin(self.b,w2,laws,owner="owner",context="scope")[0]
        cat2=issue_law_catalog(self.b,w2,laws,p2).catalog
        self.assertFalse(verify_source_diagnostic_current(w2,q,r,binding=self.b,catalog=cat2,pin=p2,laws=laws,total_work_units=100000).ok)
