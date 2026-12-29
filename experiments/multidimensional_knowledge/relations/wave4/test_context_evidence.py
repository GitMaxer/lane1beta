import unittest
from dataclasses import replace
from context_discovery import discover,training_assign,sensory_candidates
from context_evidence import *
from run_wave4 import build
class TestContextEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.p,cls.meta=build(181)
    def row(self,name):return self.p[name][0]
    def decision(self,name,arm='local_chart'):
        q,expected,_,_=self.row(name);return self.m.decide(q,arm),expected
    def test_discovery_no_count(self):
        self.assertEqual(len(self.m.discovery.clusters),4);self.assertEqual(self.m.discovery.admitted_anchor_count,48)
    def test_ambiguous_with_independent_witness(self):
        out,expected=self.decision('ambiguous_context_with_witness');self.assertEqual(out.identity,expected);self.assertEqual(out.witness_matches,2)
    def test_missing_no_witness(self):
        out,_=self.decision('missing_context_without_witness');self.assertIsNone(out.identity)
    def test_disable_witness(self):
        req,*_=self.row('ambiguous_context_with_witness');self.assertIsNone(self.m.decide(req,use_witness=False).identity)
    def test_lexical_unseen_phrase(self):
        q,expected,*_=self.row('withheld_marker_variant')
        self.assertNotIn(q.current_marker,{w for w,_ in self.m.marker_train});self.assertEqual(self.m.decide(q).identity,expected)
    def test_switch_only_observed(self):
        for name in ('known_observed_switch','known_hypothetical_chain','unseen_observed_switch_two_witnesses'):
            out,y=self.decision(name);self.assertEqual(out.identity,y)
        for name in ('unknown_hypothetical_switch','unseen_observed_switch_no_witness','unseen_observed_switch_one_witness'):
            self.assertIsNone(self.decision(name)[0].identity)
        self.assertEqual(self.decision('unknown_hypothetical_switch')[0].failed_step,1)
    def test_conflict(self):
        for name in ('conflicting_sensor_marker','contradictory_switch','unsupported_far_sensor','unknown_marker_missing_sensor'):
            self.assertIsNone(self.decision(name)[0].identity)
    def test_witness_duplicate_refused(self):
        q,*_=self.row('ambiguous_context_with_witness');w=q.observed_witnesses[0]
        with self.assertRaises(ValueError):self.m.decide(replace(q,observed_witnesses=(w,replace(w,tick=20))))
    def test_witness_current_query_refused(self):
        q,*_=self.row('ambiguous_context_with_witness');uid,_,_=self.m.planner.parse(q.raw_query);w=q.observed_witnesses[0]
        with self.assertRaises(ValueError):self.m.decide(replace(q,observed_witnesses=(replace(w,before=uid),q.observed_witnesses[1])))
    def test_future_witness_refused(self):
        q,*_=self.row('ambiguous_context_with_witness');w=q.observed_witnesses[0]
        with self.assertRaises(ValueError):self.m.decide(replace(q,observed_witnesses=(replace(w,tick=q.query_tick),)))
    def test_overlap_not_context_identification(self):
        m,p,meta=build(181,True);self.assertEqual(len(m.discovery.clusters),3);self.assertTrue(m.discovery.complete_support)
        for q,*_ in p['ambiguous_context_with_witness']:self.assertIsNone(m.decide(q).identity)
    def test_invalid_nonfinite_context(self):
        with self.assertRaises(ValueError):sensory_candidates(self.m.discovery,(float('nan'),0))
if __name__=='__main__':unittest.main()
