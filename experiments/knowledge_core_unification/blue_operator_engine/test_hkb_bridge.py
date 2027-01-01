import unittest
import numpy as np
from .hkb_bridge import *
from .engine import OperatorBank,Program,ZonePage
from ..hkb.example import new_body,packet,witness

class TestHKBBridge(unittest.TestCase):
    def setUp(self):
        self.body=new_body()
        self.body.write(witness('fit1','fit-g1'))
        self.body.write(witness('fit2','fit-g2'))
        self.body.write(witness('cal1','cal-g1',event='e2',left='bob',right='eva'))
        self.body.write(witness('cal2','cal-g2',event='e2',left='bob',right='eva'))
        self.f=KnowledgeFrame(np.linspace(-.2,.2,64))
        pages=[ZonePage(Program('object',(),'object'),np.eye(24))]
        self.reader=PreparedResonator(OperatorBank({},{}),self.f,pages)
        self.bridge=BoundOperatorReader(self.body,self.reader,[packet('alice')],[packet('bob')])
    def test_channels_exact_and_unknown_not_fact(self):
        for who in ('alice','held'):
            q=packet(who);old=self.body.interact(q)
            a=self.bridge.read(q,self.f,[1])
            self.assertEqual(a.hkb.evidence,old.evidence)
            self.assertEqual(a.hkb.prediction.features,old.prediction.features)
            self.assertEqual(a.hkb.candidates,old.candidates)
            self.assertEqual(a.operator_status,'hypothesis')
            self.assertFalse(a.execution_permitted)
            np.testing.assert_array_equal(a.resonance.values[0],self.f.h[:24])
        self.assertEqual(self.body.read(packet('held')).status,'unknown')
    def test_revisions_refuse_and_unrelated_preserve(self):
        a=self.bridge.read(packet('alice'),self.f,[1])
        self.body.write(witness('other1','other-g1',event='eve',left='eva',right='alice',context='evening',time=2))
        self.body.write(witness('other2','other-g2',event='eve',left='eva',right='alice',context='evening',time=2))
        self.assertTrue(self.bridge.current(a,self.f,[1]))
        self.assertEqual(self.bridge.read(packet('alice'),self.f,[1]).resonance.frame_identity,a.frame_identity)
        self.body.write(witness('fit1','fit-g1',revision=1,right='eva'),expected_prior=0)
        self.assertFalse(self.bridge.current(a,self.f,[1]))
        b=self.bridge.read(packet('alice'),self.f,[1]);self.assertEqual(b.hkb.evidence.status,'conflict')
        self.assertIsNone(b.resonance)
        c=self.bridge.read(packet('bob'),self.f,[1]);self.assertEqual(c.operator_status,'stale_dependencies')
        self.assertIsNone(c.resonance)
    def test_recomputed_receipt_refuses_tamper(self):
        from dataclasses import replace
        a=self.bridge.read(packet('alice'),self.f,[1])
        self.assertTrue(self.bridge.current(a,self.f,[1]))
        self.assertFalse(self.bridge.current(replace(a,gate_digest='bad'),self.f,[1]))
        self.assertFalse(self.bridge.current(a,KnowledgeFrame(self.f.h*2),[1]))
        evil=replace(a.resonance,values=a.resonance.values+1)
        self.assertFalse(self.bridge.current(replace(a,resonance=evil),self.f,[1]))
    def test_epoch_cache_exact_and_local_revision(self):
        cached=BoundOperatorReader(self.body,self.reader,[packet('alice')],[packet('bob')],cache_dependencies=True)
        for _ in range(5):
            a=cached.read(packet('alice'),self.f,[1])
            z=self.bridge.read(packet('alice'),self.f,[1])
            np.testing.assert_array_equal(a.resonance.values,z.resonance.values)
        self.assertEqual(cached.dependency_reads,2)
        self.assertEqual(self.bridge.dependency_reads,10)
        self.body.write(witness('unrelated1','other1',event='eve',left='eva',right='alice',context='evening',time=2))
        a=cached.read(packet('alice'),self.f,[1]);self.assertEqual(a.operator_status,'hypothesis')
        self.assertEqual(cached.dependency_reads,4)
        self.body.write(witness('fit1','fit-g1',revision=1,right='eva'),expected_prior=0)
        self.assertEqual(cached.read(packet('bob'),self.f,[1]).operator_status,'stale_dependencies')
    def test_journal_guard_cross_context_and_new_competing_event(self):
        cached=BoundOperatorReader(self.body,self.reader,[packet('alice')],[packet('bob')],cache_dependencies=True,journal_locality=True)
        self.assertTrue(cached.dependencies_current())
        self.body.write(witness('unrelated','other-group',event='unrelated',left='eva',right='alice',context='evening',time=2))
        self.assertTrue(cached.dependencies_current());self.assertEqual(cached.dependency_reads,2)
        # Another event for the same source-role query must invalidate even
        # though all original pins are unchanged.
        change=self.body.write(witness('compete','new-group',event='e9',left='alice',right='eva'))
        self.assertFalse(cached.dependencies_current())
        self.body.revoke(change.receipt)
        self.assertTrue(cached.dependencies_current())
        # Same scope+event in another context can create Atlas conflict.
        change=self.body.write(witness('other-context','separate-group',event='e1',left='alice',right='eva',context='evening',time=2))
        self.assertEqual(cached.dependencies_current(),self.bridge.dependencies_current())
        self.assertFalse(cached.dependencies_current())
        self.body.revoke(change.receipt)
        self.assertEqual(cached.dependencies_current(),self.bridge.dependencies_current())
    def test_overlap_foreign_and_location(self):
        with self.assertRaises(ValueError):BoundOperatorReader(self.body,self.reader,[packet('alice')],[packet('alice')])
        a=self.bridge.read(packet('alice'),self.f,[1])
        another=BoundOperatorReader(self.body,self.reader,[packet('alice')],[packet('bob')])
        self.assertFalse(another.current(a,self.f,[1]))
        b=self.bridge.read(packet('alice',context='evening',time=2),self.f,[1])
        self.assertEqual(b.operator_status,'location_refused')
if __name__=='__main__':unittest.main()
