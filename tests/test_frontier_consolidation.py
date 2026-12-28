import unittest
from dataclasses import replace

from tools.probes.frontier_causal_stability import Observation, Signal, Drift, Admission
from tools.probes.frontier_address_admission import AddressLedger, Release
from tools.probes.frontier_consolidation import (FACTORS, RoleGain, TrialDecision, combine_old,
    judge, next_factor, scale_gain, verify_gain_trace)


class ConsolidationContracts(unittest.TestCase):
    def setUp(self):
        self.roles=(RoleGain(0,7,2.,1.,1.),RoleGain(1,9,1.2,.6,.6))
        self.accept=Admission("accepted_research_candidate",(),Drift(True,.8,"a",0),.1)
        self.ledger=AddressLedger.from_source((4,9)).allocate((4,9,7))
        self.release=Release("research_release_eligible",(),AddressLedger.from_source((4,9,7)))

    def verify(self, **kw):
        args=dict(factor=.5,targets=(7,9),roles=self.roles,batch_gain=1.2,reward=2.)
        args.update(kw)
        return verify_gain_trace(**args)

    def judge(self, **kw):
        args=dict(factor=.5,gain_trace_verified=True,release=self.release,restored=True,
                  quarantine=self.accept,released=self.accept)
        args.update(kw)
        return judge(**args)

    def test_scale_never_overrides_physiology(self):
        for f in FACTORS:
            self.assertEqual(scale_gain(0.,f),0.)
            self.assertEqual(scale_gain(2.2,f),2.2*f)
        for bad in (True,-.2,2.21,float('nan'),float('inf')):
            with self.assertRaises(ValueError):scale_gain(bad,.5)
        for bad in (0.,.1,1.5,True):
            with self.assertRaises(ValueError):scale_gain(1.,bad)

    def test_native_trace_matches_both_receivers(self): self.assertTrue(self.verify())
    def test_rejects_mismatched_sll_gain(self):
        self.assertFalse(self.verify(roles=(replace(self.roles[0],received=2.),self.roles[1])))
    def test_rejects_mismatched_dendritic_batch(self): self.assertFalse(self.verify(batch_gain=2.))
    def test_rejects_nonfinite_trace(self): self.assertFalse(self.verify(batch_gain=float('nan')))
    def test_rejects_missing_or_wrong_role(self):
        for roles in (self.roles[:1],self.roles[::-1],(self.roles[0],replace(self.roles[1],target=7))):
            self.assertFalse(self.verify(roles=roles))
    def test_rejects_zero_gate_as_success(self):
        self.assertFalse(self.verify(roles=(replace(self.roles[0],native=0.,applied=0.,received=0.),self.roles[1])))
    def test_combine_keeps_all_constraints(self):
        a=Observation((Signal('a',1.,.1),),True,'scope')
        b=Observation((Signal('b',2.,.1),),True,'scope')
        self.assertEqual(combine_old((a,b)).rows,a.rows+b.rows)
        with self.assertRaises(ValueError):combine_old((a,a))
        with self.assertRaises(ValueError):combine_old((a,replace(b,read_scope='other')))
    def test_missing_anchor_not_averaged(self):
        a=Observation((Signal('a',1.,.1),),True,'scope')
        b=Observation((),False,'scope','eventless')
        result=combine_old((a,b))
        self.assertFalse(result.eventful);self.assertEqual(result.rows,())
    def test_judge_requires_all_gates(self):
        self.assertTrue(self.judge().qualified)
        for kw in (dict(gain_trace_verified=False),dict(restored=False),
              dict(release=Release('quarantined',('no_credit',),self.ledger)),
              dict(quarantine=replace(self.accept,status='rejected',reasons=('old_read_unavailable',))),
              dict(released=replace(self.accept,old=Drift(True,1.1,'a',1)))):
            self.assertFalse(self.judge(**kw).qualified)
    def test_bounded_backoff(self):
        hist=()
        for gain in FACTORS:
            self.assertEqual(next_factor(hist),gain)
            hist+=(TrialDecision(gain,False,('rejected',)),)
        self.assertIsNone(next_factor(hist))
    def test_first_qualified_stops_ladder(self):
        self.assertIsNone(next_factor((TrialDecision(1.,True,()),)))
        self.assertIsNone(next_factor((TrialDecision(1.,False,('x',)),TrialDecision(.5,True,()))))
    def test_rollback_failure_hard_stop(self):
        self.assertIsNone(next_factor((TrialDecision(1.,False,('origin_not_restored',)),)))
    def test_rejects_skipped_outcome_and_after_terminal(self):
        for hist in ((TrialDecision(.5,False,('x',)),),
                     (TrialDecision(1.,True,()),TrialDecision(.5,False,('x',))),
                     (TrialDecision(1.,False,()),)):
            with self.assertRaises(ValueError):next_factor(hist)

if __name__=='__main__':unittest.main()
