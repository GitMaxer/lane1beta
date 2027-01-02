"""Actual same-call explicit source-exclusion batching without source caching."""
from dataclasses import replace
import inspect
import os
import unittest
from unittest.mock import patch

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .nested_source_fused import qualify_nested_sources_once
from .nested_source_completeness import verify_source_diagnostic_tables_current
from .nested_source_batch import SourceExclusionRequest,qualify_nested_source_batch
from . import nested_source_batch
from .test_nested_source_independence import fixture,oracle


class ActualSourceBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.b=bind_hkb_read(cls.c.read)
    def args(self,w,laws):
        p=caller_catalog_pin(self.b,w,laws,owner="owner",context="scope")[0]
        cat=issue_law_catalog(self.b,w,laws,p).catalog
        return dict(binding=self.b,catalog=cat,pin=p,laws=laws)
    def one(self,w,laws,q,reqs,cap=1000000,**kw):
        return qualify_nested_source_batch(w,q,reqs,total_work_units=cap,**self.args(w,laws),**kw)
    def reqs(self):
        return (SourceExclusionRequest("r1",()),
                SourceExclusionRequest("r2",("head1",)),
                SourceExclusionRequest("r3",("fit-sibling",)),
                SourceExclusionRequest("r4",("head2",),True))
    def test_exact_same_query_all_requests_oracle_fused_parity(self):
        w,laws,q=fixture(self.c,nheads=8);requests=self.reqs()
        r=self.one(w,laws,q,requests)
        self.assertEqual(r.complete_requests,len(requests))
        self.assertTrue(r.final_current_pin_verified)
        self.assertEqual(r.strict_base_reads,1)
        self.assertFalse(r.hkb_support_qualified)
        total=0
        for req,out in zip(requests,r.outcomes):
            self.assertIs(out.diagnostic.base,r.base)
            self.assertEqual(out.diagnostic.base_work,0)
            expected=oracle(w,laws,q,req.caller_exclusions,req.pairwise_distinct_leaves)
            actual={(c.object,c.head_group):c.status for c in out.diagnostic.candidates}
            self.assertEqual(actual,expected)
            a=qualify_nested_sources_once(w,q,total_work_units=1000000,
                      caller_exclusions=req.caller_exclusions,pairwise_distinct_leaves=req.pairwise_distinct_leaves,
                      producer_mode=req.producer_mode,table_mode=req.table_mode,**self.args(w,laws))
            self.assertTrue(a.final_current_pin_verified)
            self.assertEqual(out.diagnostic.candidates,a.diagnostic.candidates)
            total+=a.work_units
        self.assertLess(r.work_units,total)
    def test_one_actual_base_every_request_independent_even_duplicate_constraints(self):
        w,laws,q=fixture(self.c,nheads=8)
        requests=tuple(SourceExclusionRequest(f"same-{j}",("head1",)) for j in range(3))
        base=nested_source_batch.read_qualified_catalog
        idx=nested_source_batch._Index;closed=nested_source_batch._ClosedSlots
        verify=nested_source_batch.verify_source_witnesses
        with patch.object(nested_source_batch,"read_qualified_catalog",wraps=base) as bc, \
             patch.object(nested_source_batch,"_Index",wraps=idx) as pi, \
             patch.object(nested_source_batch,"_ClosedSlots",wraps=closed) as ti, \
             patch.object(nested_source_batch,"verify_source_witnesses",wraps=verify) as vi:
            r=self.one(w,laws,q,requests)
        self.assertEqual(r.complete_requests,3)
        self.assertEqual(bc.call_count,1)
        self.assertEqual(pi.call_count,3)
        self.assertEqual(ti.call_count,3)
        self.assertEqual(vi.call_count,3)
        self.assertEqual(r.outcomes[0].diagnostic.candidates,r.outcomes[1].diagnostic.candidates)
        self.assertEqual(r.outcomes[0].work_units,r.outcomes[1].work_units)
        params=inspect.signature(qualify_nested_source_batch).parameters
        for key in ("base","result","lease"):self.assertNotIn(key,params)
    def test_signed_looking_groups_opaque_duplicate_fit_and_pairwise(self):
        w,laws,q=fixture(self.c,nheads=8)
        # Actual HKB observations remain positive; '+'/'-' in provenance names
        # are opaque distinct group identities, not invented factual polarity.
        rename={"head1":"source:+","head2":"source:-","fit-sibling":"fit:+","r-safe":"source:distinct"}
        obs=tuple(replace(f,source=rename.get(f.source,f.source)) for f in w.facts)
        w=self.c.Map(w.entities,w.roles,obs)
        laws=tuple(replace(l,sources=tuple(rename.get(x,x) for x in l.sources),
                     fit_versions=(("scope",w.scope_versions["scope"]),)) for l in laws)
        reqs=(SourceExclusionRequest("plus",("source:+",)),
              SourceExclusionRequest("minus",("source:-",)),
              SourceExclusionRequest("fit",("fit:+",)),
              SourceExclusionRequest("strict",(),True))
        r=self.one(w,laws,q,reqs)
        self.assertEqual(r.complete_requests,4)
        for req,out in zip(reqs,r.outcomes):
            self.assertEqual({(v.object,v.head_group):v.status for v in out.diagnostic.candidates},
                             oracle(w,laws,q,req.caller_exclusions,req.pairwise_distinct_leaves))
        for out in r.outcomes:
            # Duplicate head source group counted once, signed names unchanged.
            self.assertEqual(sum(v.head_group=="source:+" for v in out.diagnostic.candidates),1)
    def test_aggregate_exact_cap_partial_and_explicit_per_request_limit(self):
        w,laws,q=fixture(self.c);reqs=self.reqs()
        full=self.one(w,laws,q,reqs)
        self.assertEqual(full.complete_requests,4)
        for cap in range(0,full.work_units,37):
            r=self.one(w,laws,q,reqs,cap=cap)
            self.assertLessEqual(r.work_units,cap)
            self.assertLess(r.complete_requests,4)
            for out in r.outcomes:
                if out.diagnostic is not None:
                    self.assertTrue(r.final_current_pin_verified)
                    self.assertEqual({(v.object,v.head_group):v.status for v in out.diagnostic.candidates},
                       oracle(w,laws,q,out.request.caller_exclusions,out.request.pairwise_distinct_leaves))
        self.assertEqual(self.one(w,laws,q,reqs,cap=full.work_units).complete_requests,4)
        constrained=(replace(reqs[0],max_work_units=1),*reqs[1:])
        partial=self.one(w,laws,q,constrained)
        self.assertEqual(partial.outcomes[0].status,"deferred")
        self.assertLessEqual(partial.outcomes[0].work_units,1)
        self.assertEqual(partial.complete_requests,3)
    def test_actual_stale_catalog_and_conflict_refuse_all_requests(self):
        w,laws,q=fixture(self.c)
        args=self.args(w,laws);new=w.revise(retract=("head-0",))
        r=qualify_nested_source_batch(new,q,self.reqs(),total_work_units=1000000,**args)
        self.assertEqual(r.complete_requests,0)
        self.assertFalse(r.final_current_pin_verified)
        for key in ("head_conflict","body_conflict"):
            w,laws,q=fixture(self.c,**{key:True})
            r=self.one(w,laws,q,self.reqs())
            self.assertEqual(r.complete_requests,0)
            self.assertTrue(all(x.diagnostic is None for x in r.outcomes))
    def test_final_current_check_revokes_all_prepared_outputs(self):
        w,laws,q=fixture(self.c)
        with patch.object(nested_source_batch,"_binding_current",return_value=False):
            r=self.one(w,laws,q,self.reqs())
        self.assertEqual(r.reason,"batch_final_current_pin_mismatch")
        self.assertEqual(r.complete_requests,0)
        self.assertFalse(r.final_current_pin_verified)
        self.assertTrue(all(x.diagnostic is None for x in r.outcomes))
        self.assertTrue(all(x.witness_work>0 for x in r.outcomes))
    def test_external_batch_receipt_public_verifier_rechecks_current_and_tamper(self):
        w,laws,q=fixture(self.c);reqs=self.reqs();r=self.one(w,laws,q,reqs)
        diag=r.outcomes[0].diagnostic;req=reqs[0];args=self.args(w,laws)
        v=verify_source_diagnostic_tables_current(w,q,diag,total_work_units=1000000,
                     caller_exclusions=req.caller_exclusions,pairwise_distinct_leaves=req.pairwise_distinct_leaves,**args)
        self.assertTrue(v.ok)
        forged=replace(diag,candidates=diag.candidates[:-1])
        self.assertFalse(verify_source_diagnostic_tables_current(w,q,forged,total_work_units=1000000,
                     caller_exclusions=req.caller_exclusions,pairwise_distinct_leaves=req.pairwise_distinct_leaves,**args).ok)
        # Same base but different explicit caller constraints is not authorized.
        self.assertFalse(verify_source_diagnostic_tables_current(w,q,diag,total_work_units=1000000,
                     caller_exclusions=("head1",),**args).ok)
    def test_invalid_batch_shape_and_ineligible_request_do_not_hide_others(self):
        w,laws,q=fixture(self.c)
        with self.assertRaises(ValueError):self.one(w,laws,q,(SourceExclusionRequest("x",()),SourceExclusionRequest("x",())))
        with self.assertRaises(ValueError):self.one(w,laws,q,(SourceExclusionRequest("x",("a","a")),))
        with self.assertRaises(ValueError):self.one(w,laws,q,self.reqs(),max_requests=2)
        reqs=(SourceExclusionRequest("ineligible",(),producer_mode="fixed_fit_masks"),*self.reqs())
        r=self.one(w,laws,q,reqs)
        self.assertEqual(r.outcomes[0].status,"refused")
        self.assertEqual(r.complete_requests,4)
    def test_internal_independent_table_mismatch_aborts_all_batch_outputs(self):
        w,laws,q=fixture(self.c)
        fn=nested_source_batch._compute;calls=0
        def corrupt(*a,**kw):
            nonlocal calls
            calls+=1
            r=fn(*a,**kw)
            return (r[0][:-1],r[1],r[2],r[3]) if calls==2 else r
        with patch.object(nested_source_batch,"_compute",side_effect=corrupt):
            r=self.one(w,laws,q,self.reqs())
        self.assertEqual(r.reason,"batch_internal_table_mismatch")
        self.assertEqual(r.complete_requests,0)
        self.assertTrue(all(x.diagnostic is None for x in r.outcomes))
        self.assertEqual(r.outcomes[-1].status,"not_attempted")

    def test_aggregate_output_cap_does_not_expose_partial_receipt(self):
        w,laws,q=fixture(self.c);reqs=self.reqs()
        r=self.one(w,laws,q,reqs,max_batch_candidates=3)
        self.assertLessEqual(sum(len(x.diagnostic.candidates) for x in r.outcomes if x.diagnostic),3)
        self.assertTrue(any(x.reason=="batch_output_shape_limit" for x in r.outcomes))
        r=self.one(w,laws,q,reqs,max_batch_witness_nodes=0)
        self.assertTrue(all(not x.diagnostic.nodes for x in r.outcomes if x.diagnostic))
        self.assertTrue(any(x.reason=="batch_output_shape_limit" for x in r.outcomes))
