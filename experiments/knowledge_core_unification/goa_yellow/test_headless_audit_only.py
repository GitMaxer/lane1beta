import os,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_headless_audit import *
from .headless_audit_only import read_headless_nonfunctional_rule_audit
from . import headless_audit_only as mod
@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class HeadlessAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def call(self,c,cap=1024,**changes):
        args=dict(owner='owner',generation=c.w.version,context=c.context,scope_version=c.w.scope_versions.get(c.context,''),laws=c.laws,budget=cap,omit_intermediate_observation=True);args.update(changes)
        return read_headless_nonfunctional_rule_audit(self.b,c.w,c.q,**args)
    def test_exact_common_final_proof_and_cost(self):
        for f in ('single','branching','guard_inactive','guard_conflict','body_conflict','unknown'):
            c=fixture(self.h,371701,f,'primary');z=self.call(c);base=read_path(c.w,owner='owner',context=c.context,query=c.q,laws=c.laws,budget=1024,audit_laws=True)
            self.assertTrue(z.final_current_pin_verified);self.assertIsNotNone(z.read);self.assertIsNone(z.read.direct_stage);self.assertEqual(z.read.result,base.result);self.assertEqual(z.read.plan.view,base.plan.view)
            self.assertLess(z.work_units,base.work_units);self.assertEqual(z.work_units,z.read.work_units+z.admission_work+z.final_pin_work)
            self.assertFalse(z.execution_permitted or z.write_permitted or z.hkb_support_qualified)
    def test_reject_unsupported_low_caps_observed_or_functional_and_missing_pin(self):
        for f in ('observed_only','functional_control','filtered_control','no_law_control','competing','absent_scope'):
            c=fixture(self.h,371701,f,'primary')
            with patch.object(mod,'read_path',side_effect=AssertionError('unsupported must fail before proof')):
                z=self.call(c)
            self.assertEqual(z.status,'refused');self.assertIsNone(z.read)
        c=fixture(self.h,371701,'single','primary')
        with patch.object(mod,'read_path',side_effect=AssertionError('low cap must not run')):
            z=self.call(c,91)
        self.assertEqual(z.status,'deferred');self.assertEqual(z.work_units,0)
        self.assertEqual(self.call(c,omit_intermediate_observation=False).status,'refused')
        self.assertEqual(self.call(c,generation='stale').status,'refused')
        self.assertEqual(self.call(c,scope_version='wrong').status,'refused')
        self.assertEqual(read_headless_nonfunctional_rule_audit(None,c.w,c.q,owner='owner',generation=c.w.version,context='C',scope_version=c.w.scope_versions['C'],laws=c.laws,budget=1024,omit_intermediate_observation=True).status,'refused')
    def test_nonempty_long_head_identifier_must_not_omit(self):
        h=self.h;c=fixture(h,371701,'single','primary');w=h.Map(dict(c.w.entities),c.w.roles,(*c.w.facts,h.Fact('x'*1025,'C','s','head','v','src')))
        z=self.call(replace(c,w=w));self.assertEqual(z.status,'refused');self.assertEqual(z.reason,'current_empty_observation_slot_required')
    def test_stale_and_wrong_head_preserved(self):
        for f in ('wrong_head',):
            c=fixture(self.h,371701,f,'primary');z=self.call(c)
            self.assertEqual(z.read.stop,'invalid_or_competing_head');self.assertIsNone(z.read.result)
        c=fixture(self.h,371701,'single','primary');law=self.h.Law('stale',('p','q'),'head',fit_versions=(('C','bad'),));z=self.call(replace(c,laws=(law,)))
        self.assertEqual(z.read.stop,'stale_law');self.assertIsNone(z.read.result)
    def test_actual_independent_omitted_slot_refused(self):
        c=fixture(self.h,371701,'branching','primary')
        from . import path_read as pr
        def wrap(orig):
            def corrupt(*a,**kw):
                good=orig(*a,**kw);v=good.view;target=next(s for s in reversed(v.slots) if s.edge_ids);keys=set(target.edge_ids)
                return replace(good,view=replace(v,edges=tuple(e for e in v.edges if e.id not in keys),slots=tuple(s for s in v.slots if s!=target)))
            return corrupt
        with patch.object(pr,'extract_path_view',side_effect=wrap(pr.extract_path_view)),patch.object(pr,'extract_linear_view',side_effect=wrap(pr.extract_linear_view)):
            z=self.call(c)
        self.assertIsNotNone(z.read);self.assertIsNone(z.read.result);self.assertFalse(z.read.independent_plan);self.assertTrue(z.read.stop.startswith('view_refused:'))
    def test_malformed_proof_name_fails_closed_full_conservative_charge(self):
        c=fixture(self.h,371701,'single','primary');law=self.h.Law('x'*1025,('p','q'),'head');z=self.call(replace(c,laws=(law,)))
        self.assertEqual(z.status,'refused');self.assertIsNone(z.read);self.assertEqual(z.work_units,1024)
if __name__=='__main__':unittest.main()
