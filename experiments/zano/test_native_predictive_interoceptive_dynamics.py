import unittest
import torch
from native_evidence_adaptive_plasticity import EvidenceSession
from native_predictive_interoceptive_dynamics import InteroceptiveSession
from predictive_interoceptive_dynamics import InteroceptionPolicy
from test_native_recurrent_neurogenesis import owner
from test_native_adaptive_connectome_consolidation import trial


class NativeInteroceptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)
    def test_shadow_exact_physical_parity_and_prior_cutoff(self):
        o=owner();a=EvidenceSession(o,"coverage");b=InteroceptiveSession(o,"intero_shadow")
        for i in range(64):
            e=trial(i,i//24);x=a.train(e);y=b.train(e)
            for k in ("uid","decision","feature","witness","motifs","activity","store_sha256","after_sha256","tokens","pending_coverage"):
                self.assertEqual(x[k],y[k])
            z=y["structure"]
            if z:self.assertEqual(x["structure"],{k:v for k,v in z.items() if k not in ("prediction","intero_prediction")})
            if y["intero_state"]:
                for s in y["intero_state"].values():self.assertLess(s["prediction"].cutoff,i)
        self.assertGreater(a.edits,0);self.assertEqual(a.edits,b.edits);self.assertEqual(a.probe_ticks,b.probe_ticks)
    def test_renewal_early_uses_complete_actual_tape(self):
        s=InteroceptiveSession(owner(),"renewal_early");fast=[]
        for i in range(68):
            q=s.train(trial(i,i//22 if i<44 else 2));r=q["structure"]
            if r and r.get("accelerated") and r["kind"]=="validate":fast.append(r)
        self.assertTrue(fast)
        self.assertTrue(any(r["verdict"] and r["verdict"].accepted for r in fast))
        for r in fast:
            self.assertEqual(tuple(x.episode_id for x in r["coverage"]["samples"]),r["ids"])
            if r["verdict"]:self.assertTrue(r["rollback"]);self.assertEqual(len(r["certificates"]),len(r["ids"]))
        s.budget.check()
    def test_insufficient_confidence_defers_without_standard_veto(self):
        s=InteroceptiveSession(owner(),"confident_early",interoception=InteroceptionPolicy(min_reports=24))
        for i in range(70):s.train(trial(i,i//22 if i<44 else 2))
        self.assertEqual(s.fast_nominations,0);self.assertGreater(s.confidence_deferrals,0)
        self.assertGreater(s.edits,0);s.budget.check()
