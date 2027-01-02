"""One strict current base producer+independent source completeness."""
from dataclasses import replace
import inspect
import os
import unittest
from unittest.mock import patch

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .nested_source_independence import qualify_nested_sources
from .nested_source_completeness import verify_source_diagnostic_tables_current
from .nested_source_fused import qualify_nested_sources_once
from . import nested_source_fused, nested_source_completeness
from .test_nested_source_independence import fixture,oracle


class ActualFusedSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.b=bind_hkb_read(cls.c.read)
    def args(self,w,laws):
        p=caller_catalog_pin(self.b,w,laws,owner="owner",context="scope")[0]
        cat=issue_law_catalog(self.b,w,laws,p).catalog
        return dict(binding=self.b,catalog=cat,pin=p,laws=laws)
    def one(self,w,laws,q,cap=1000000,**kw):
        return qualify_nested_sources_once(w,q,total_work_units=cap,**self.args(w,laws),**kw)
    def reference(self,w,laws,q,cap=1000000,producer="shared_masks",table="auto_projected_tables",**kw):
        args=self.args(w,laws)
        r=qualify_nested_sources(w,q,total_work_units=cap,mode=producer,**args,**kw)
        v=verify_source_diagnostic_tables_current(w,q,r,total_work_units=cap-r.work_units,
                     mode=table,**args,**kw)
        return r,v
    def test_exact_general_same_call_one_strict_base_actual_invocation(self):
        w,laws,q=fixture(self.c,nheads=8)
        f=nested_source_fused.read_qualified_catalog
        with patch.object(nested_source_fused,"read_qualified_catalog",wraps=f) as counted:
            r=self.one(w,laws,q,producer_mode="shared_masks",table_mode="projected_tables")
        self.assertEqual(counted.call_count,1)
        self.assertEqual(r.strict_base_reads,1)
        self.assertTrue(r.complete_negative_diagnostics)
        self.assertTrue(r.final_current_pin_verified)
        self.assertFalse(r.hkb_support_qualified)
        expected=oracle(w,laws,q)
        self.assertEqual({(v.object,v.head_group):v.status for v in r.diagnostic.candidates},expected)
        a,v=self.reference(w,laws,q,producer="shared_masks",table="projected_tables")
        self.assertTrue(v.ok)
        self.assertEqual(r.diagnostic.candidates,a.candidates)
        self.assertLess(r.work_units,a.work_units+v.work_units)
        params=inspect.signature(qualify_nested_sources_once).parameters
        self.assertNotIn("base",params)
        self.assertNotIn("result",params)
        self.assertNotIn("lease",params)
    def test_fixed_multiword_and_strict_general_modes(self):
        w,laws,q=fixture(self.c,nheads=82)
        laws=tuple(replace(l,sources=("head70",)) for l in laws)
        r=self.one(w,laws,q)
        self.assertTrue(r.final_current_pin_verified)
        self.assertEqual(r.producer_mode,"fixed_fit_masks")
        self.assertEqual(r.table_mode,"fixed_tables")
        self.assertEqual({(v.object,v.head_group):v.status for v in r.diagnostic.candidates},oracle(w,laws,q))
        a,v=self.reference(w,laws,q,producer="fixed_fit_masks",table="fixed_tables")
        self.assertTrue(v.ok);self.assertLess(r.work_units,a.work_units+v.work_units)
        strict=self.one(w,laws,q,pairwise_distinct_leaves=True)
        self.assertTrue(strict.final_current_pin_verified)
        self.assertEqual(strict.producer_mode,"shared_masks")
        self.assertEqual(strict.table_mode,"general_tables")
        self.assertEqual({(v.object,v.head_group):v.status for v in strict.diagnostic.candidates},
                         oracle(w,laws,q,pairwise=True))
    def test_exact_same_call_budget_atomic_no_partial_diagnostic(self):
        w,laws,q=fixture(self.c)
        f=self.one(w,laws,q)
        self.assertTrue(f.final_current_pin_verified)
        for cap in range(0,f.work_units,17):
            r=self.one(w,laws,q,cap=cap)
            self.assertLessEqual(r.work_units,cap)
            self.assertFalse(r.final_current_pin_verified)
            self.assertFalse(r.complete_negative_diagnostics)
            self.assertIsNone(r.diagnostic)
        self.assertTrue(self.one(w,laws,q,cap=f.work_units).final_current_pin_verified)
    def test_public_external_verifier_recomputes_base_and_rejects_tamper(self):
        w,laws,q=fixture(self.c);r=self.one(w,laws,q)
        vfn=nested_source_completeness.read_qualified_catalog
        with patch.object(nested_source_completeness,"read_qualified_catalog",wraps=vfn) as counted:
            v=verify_source_diagnostic_tables_current(w,q,r.diagnostic,total_work_units=1000000,**self.args(w,laws))
        self.assertTrue(v.ok);self.assertEqual(counted.call_count,1)
        diag=r.diagnostic
        forged=replace(diag,candidates=tuple(replace(c,status="no_independent_derivation",root_node=None,
                       leaf_groups=(),selected_fit_groups=()) if c.root_node is not None else c for c in diag.candidates),nodes=())
        self.assertFalse(verify_source_diagnostic_tables_current(w,q,forged,total_work_units=1000000,**self.args(w,laws)).ok)
    def test_current_conflicts_and_stale_catalog_no_diagnostic(self):
        for key in ("head_conflict","body_conflict"):
            w,laws,q=fixture(self.c,**{key:True})
            r=self.one(w,laws,q,caller_exclusions=("head1",))
            self.assertFalse(r.complete_negative_diagnostics)
            self.assertIsNone(r.diagnostic)
            self.assertEqual(r.strict_base_reads,1)
        w,laws,q=fixture(self.c)
        args=self.args(w,laws);w2=w.revise(retract=("head-0",))
        r=qualify_nested_sources_once(w2,q,total_work_units=1000000,**args)
        self.assertFalse(r.final_current_pin_verified);self.assertIsNone(r.diagnostic)
    def test_mandatory_final_pin_check_after_current_source_verification(self):
        w,laws,q=fixture(self.c)
        with patch.object(nested_source_fused,"_binding_current",return_value=False):
            r=self.one(w,laws,q)
        self.assertEqual(r.reason,"final_current_owner_catalog_pin_mismatch")
        self.assertIsNone(r.diagnostic)
        self.assertFalse(r.final_current_pin_verified)
        self.assertGreater(r.witness_work,0)
        self.assertGreater(r.final_work,0)
    def test_negative_only_and_ineligible_specialization(self):
        w,laws,q=fixture(self.c,safe=False,nheads=8)
        r=self.one(w,laws,q)
        self.assertTrue(r.complete_negative_diagnostics)
        self.assertFalse(any(c.root_node is not None for c in r.diagnostic.candidates))
        bad=self.one(w,laws,q,table_mode="fixed_tables")
        self.assertFalse(bad.complete_negative_diagnostics);self.assertIsNone(bad.diagnostic)
        bad=self.one(w,laws,q,producer_mode="fixed_fit_masks")
        self.assertFalse(bad.complete_negative_diagnostics);self.assertIsNone(bad.diagnostic)
