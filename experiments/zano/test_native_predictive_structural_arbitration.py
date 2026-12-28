import unittest
import numpy as np
import torch
from native_predictive_structural_arbitration import PredictionSession
from native_evidence_adaptive_plasticity import EvidenceSession
from test_native_adaptive_connectome_consolidation import trial
from test_native_recurrent_neurogenesis import owner


class NativePredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_shadow_never_changes_physical_state(self):
        o=owner();a=EvidenceSession(o,"coverage");b=PredictionSession(o,"shadow");issued=0
        for i in range(64):
            e=trial(i,i//24);x=a.train(e);y=b.train(e)
            for k in ("uid","decision","feature","witness","motifs","activity","store_sha256","after_sha256","tokens","pending_coverage"):
                self.assertEqual(x[k],y[k])
            z=y["structure"]
            if z:
                self.assertEqual(x["structure"],{k:v for k,v in z.items() if k!="prediction"})
                if z["kind"]=="nominate" and z["nomination"]:
                    self.assertEqual(z["prediction"].cutoff,i);issued+=1
            r=y["state_prediction"]
            if r:self.assertLess(r["local"].cutoff,i);self.assertLess(r["global_prior"].cutoff,i)
        self.assertGreater(issued,0);self.assertGreater(a.edits,0)
        self.assertEqual(a.store.digest(),b.store.digest())
        self.assertEqual(a.probe_ticks,b.probe_ticks)

    def test_predictive_does_not_skip_negative_tape_or_causal_gate(self):
        s=PredictionSession(owner(),"predictive_full");valid=0
        for i in range(64):
            q=s.train(trial(i,i//24,target=6 if i%8<3 else 7))
            r=q["structure"]
            if r and r["kind"]=="validate" and r["nomination"]:
                valid+=1;self.assertEqual(r["prediction"].cutoff,r["nomination"].cutoff)
                self.assertEqual(tuple(x.episode_id for x in r["coverage"]["samples"]),r["ids"])
                if r["verdict"]:
                    self.assertEqual(len(r["certificates"]),len(r["ids"]))
                    self.assertTrue(r["rollback"]);self.assertEqual(r["coverage"]["status"],"covered")
                if r["reason"]=="coverage_timeout":self.assertEqual(r["actual_ticks"],0)
        self.assertGreater(valid,0);s.budget.check()
