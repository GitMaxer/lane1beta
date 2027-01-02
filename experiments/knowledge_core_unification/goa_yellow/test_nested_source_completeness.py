"""Independent exact closed exclusion tables against current actual HKB."""
from dataclasses import replace
import os
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .nested_source_independence import (qualify_nested_sources,verify_source_diagnostic_current,
                                         IndependenceBudget)
from .nested_source_completeness import verify_source_diagnostic_tables_current
from .test_nested_source_independence import fixture,oracle


class ActualSourceCompleteness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.b=bind_hkb_read(cls.c.read)
    def setup(self,w,laws,q,**kw):
        pin=caller_catalog_pin(self.b,w,laws,owner="owner",context="scope")[0]
        cat=issue_law_catalog(self.b,w,laws,pin).catalog
        args=dict(binding=self.b,catalog=cat,pin=pin,laws=laws)
        r=qualify_nested_sources(w,q,total_work_units=1000000,**args,**kw)
        return r,args
    def verify(self,w,q,r,args,**kw):
        cap=kw.pop("total_work_units",1000000)
        return verify_source_diagnostic_tables_current(w,q,r,total_work_units=cap,**args,**kw)
    def test_general_and_scalar_independent_complete_parity(self):
        w,laws,q=fixture(self.c,nheads=8)
        r,args=self.setup(w,laws,q)
        self.assertTrue(r.support_complete)
        for mode in ("general_tables","scalar_tables","auto_tables"):
            v=self.verify(w,q,r,args,mode=mode)
            self.assertTrue(v.ok)
            self.assertTrue(v.complete_negative_diagnostics)
            self.assertEqual(v.candidates_checked,len(oracle(w,laws,q)))
            self.assertFalse(v.hkb_support_qualified)
            self.assertFalse(v.execution_permitted)
        scalar=verify_source_diagnostic_current(w,q,r,total_work_units=1000000,**args)
        self.assertTrue(scalar.ok)
    def test_variable_fit_sibling_overlap_negative_exact(self):
        w,laws,q=fixture(self.c,safe=False,nheads=8)
        r,args=self.setup(w,laws,q)
        self.assertTrue(r.support_complete)
        self.assertFalse(any(c.root_node is not None for c in r.candidates))
        self.assertTrue(self.verify(w,q,r,args,mode="general_tables").ok)
        self.assertTrue(self.verify(w,q,r,args,mode="scalar_tables").ok)
        self.assertFalse(self.verify(w,q,r,args,mode="fixed_tables").ok)
    def test_false_negative_even_if_witnesses_removed_and_candidate_omission(self):
        w,laws,q=fixture(self.c);r,args=self.setup(w,laws,q)
        # Entirely replace positive diagnostic inventory with false negatives
        # and remove every positive witness so positive-only validation cannot
        # catch it. Independent exact closure must.
        cs=tuple(replace(c,status="no_independent_derivation",root_node=None,
                         leaf_groups=(),selected_fit_groups=()) if c.root_node is not None else c
                 for c in r.candidates)
        forged=replace(r,candidates=cs,nodes=())
        v=self.verify(w,q,forged,args)
        self.assertFalse(v.ok);self.assertEqual(v.reason,"independent_closed_exclusion_table_mismatch")
        self.assertFalse(self.verify(w,q,replace(r,candidates=r.candidates[:-1]),args).ok)
        self.assertFalse(self.verify(w,q,replace(r,unobserved_conditional_values=("f",)),args).ok)
    def test_false_positive_and_wrong_source_still_rejected(self):
        w,laws,q=fixture(self.c,safe=False);r,args=self.setup(w,laws,q)
        c=r.candidates[0]
        forged=replace(r,candidates=(replace(c,status="independent_conditional",root_node=0),*r.candidates[1:]))
        self.assertFalse(self.verify(w,q,forged,args).ok)
        w,laws,q=fixture(self.c);r,args=self.setup(w,laws,q)
        good=next(c for c in r.candidates if c.root_node is not None)
        forged=replace(r,candidates=tuple(replace(c,leaf_groups=("forged",)) if c==good else c for c in r.candidates))
        self.assertFalse(self.verify(w,q,forged,args).ok)
    def test_fixed_common_fit_more_than_word_width_and_scalar(self):
        w,laws,q=fixture(self.c,nheads=82)
        laws=tuple(replace(l,sources=("head70",)) for l in laws)
        r,args=self.setup(w,laws,q,mode="fixed_fit_masks")
        self.assertTrue(r.support_complete)
        for mode in ("fixed_tables","fixed_scalar_tables","general_tables","auto_tables"):
            v=self.verify(w,q,r,args,mode=mode)
            self.assertTrue(v.ok)
            self.assertEqual(v.candidates_checked,len(oracle(w,laws,q)))
        self.assertEqual(self.verify(w,q,r,args).mode,"fixed_tables")
    def test_pairwise_ineligible_fixed_and_caller_exclusion(self):
        w,laws,q=fixture(self.c,pair_repeat=True,nheads=8)
        laws=tuple(replace(l,sources=("fit-common",)) for l in laws)
        r,args=self.setup(w,laws,q,pairwise_distinct_leaves=True,caller_exclusions=("head2",))
        self.assertTrue(r.support_complete)
        for mode in ("auto_tables","general_tables","scalar_tables"):
            v=self.verify(w,q,r,args,mode=mode,pairwise_distinct_leaves=True,caller_exclusions=("head2",))
            self.assertTrue(v.ok);self.assertNotEqual(v.mode,"fixed_tables")
        self.assertFalse(self.verify(w,q,r,args,mode="fixed_tables",pairwise_distinct_leaves=True,
                                     caller_exclusions=("head2",)).ok)
        self.assertFalse(self.verify(w,q,r,args,pairwise_distinct_leaves=False,caller_exclusions=("head2",)).ok)
    def test_current_conflict_cannot_be_removed_by_external_receipt(self):
        w,laws,q=fixture(self.c);r,args=self.setup(w,laws,q)
        for key in ("head_conflict","body_conflict"):
            w2,ls2,q2=fixture(self.c,**{key:True})
            _,args2=self.setup(w2,ls2,q2)
            v=self.verify(w2,q2,r,args2)
            self.assertFalse(v.ok)
            self.assertTrue(v.reason.startswith("unfiltered_base:"))
    def test_stale_generation_and_exact_budget(self):
        w,laws,q=fixture(self.c);r,args=self.setup(w,laws,q)
        full=self.verify(w,q,r,args)
        self.assertTrue(full.ok)
        for cap in range(0,full.work_units,13):
            v=self.verify(w,q,r,args,total_work_units=cap)
            self.assertLessEqual(v.work_units,cap)
            self.assertFalse(v.ok)
            self.assertFalse(v.complete_negative_diagnostics)
        self.assertTrue(self.verify(w,q,r,args,total_work_units=full.work_units).ok)
        w2=w.revise(retract=("head-0",))
        _,args2=self.setup(w2,laws,q)
        self.assertFalse(self.verify(w2,q,r,args2).ok)
        self.assertFalse(self.verify(w,q,r,args,independence_budget=IndependenceBudget(max_groups=1)).ok)
    def test_unobserved_conditional_values_and_no_laws(self):
        w,laws,q=fixture(self.c)
        r,args=self.setup(w,(),q)
        self.assertTrue(self.verify(w,q,r,args).ok)
        w=w.revise(retract=tuple(f.key for f in w.facts if f.role=="h"))
        laws=tuple(replace(l,fit_versions=(("scope",w.scope_versions["scope"]),)) for l in laws)
        r,args=self.setup(w,laws,q)
        self.assertEqual(r.unobserved_conditional_values,("d",))
        self.assertTrue(self.verify(w,q,r,args).ok)

    def test_projected_leaf_quotient_preserves_variable_fit_all_candidates(self):
        w,laws,q=fixture(self.c,nheads=16)
        # Multiple truly irrelevant groups. Their identity can affect strict
        # pairwise leaf disjointness, but not ordinary head/fit exclusion.
        w=w.revise(add=tuple(self.c.Fact(f"extra-{p}-{j}","scope",x,p,y,f"irrelevant-{p}-{j}")
                    for p,x,y in (("r","a","b"),("s","b","c"),("u","c","d"),("g","a","e"))
                    for j in range(2)))
        laws=tuple(replace(l,fit_versions=(("scope",w.scope_versions["scope"]),)) for l in laws)
        r,args=self.setup(w,laws,q)
        self.assertTrue(r.support_complete)
        for mode in ("general_tables","projected_tables","projected_scalar_tables","auto_projected_tables"):
            v=self.verify(w,q,r,args,mode=mode)
            self.assertTrue(v.ok)
            self.assertEqual(v.candidates_checked,len(oracle(w,laws,q)))
        self.assertEqual(self.verify(w,q,r,args,mode="auto_projected_tables").mode,"projected_tables")
        # Externally excluded group stays part of the relevant projection.
        r,args=self.setup(w,laws,q,caller_exclusions=("irrelevant-r-0",))
        self.assertTrue(self.verify(w,q,r,args,mode="projected_tables",caller_exclusions=("irrelevant-r-0",)).ok)

    def test_projection_is_not_valid_for_strict_pairwise(self):
        w,laws,q=fixture(self.c,pair_repeat=True,nheads=8)
        r,args=self.setup(w,laws,q,pairwise_distinct_leaves=True)
        self.assertFalse(self.verify(w,q,r,args,mode="projected_tables",pairwise_distinct_leaves=True).ok)
        v=self.verify(w,q,r,args,mode="auto_projected_tables",pairwise_distinct_leaves=True)
        self.assertTrue(v.ok);self.assertEqual(v.mode,"general_tables")
