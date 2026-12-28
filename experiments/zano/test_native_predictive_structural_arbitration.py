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
        s=PredictionSession(owner(),"predictive_full");nom=None
        for i in range(16):
            q=s.train(trial(i,0,target=6))
            r=q["structure"]
            if r and r["kind"]=="nominate" and r["nomination"]:
                nom=r["nomination"];cut=i;break
        self.assertIsNotNone(nom);self.assertEqual(nom.target,6)
        for j in range(cut+1,cut+5):
            q=s.train(trial(j,0,target=7));self.assertIsNone(q["structure"])
        rec=None
        for j in range(cut+5,cut+17):
            q=s.train(trial(j,0,target=6));r=q["structure"]
            if r and r["kind"]=="validate":rec=r;break
        self.assertIsNotNone(rec);self.assertEqual(rec["prediction"].cutoff,cut)
        self.assertEqual(rec["ids"],tuple(range(cut+1,j+1)))
        self.assertGreaterEqual(len(rec["ids"]),6)
        self.assertEqual(tuple(x.episode_id for x in rec["coverage"]["samples"]),rec["ids"])
        self.assertEqual(rec["coverage"]["status"],"covered")
        self.assertEqual(len(rec["certificates"]),len(rec["ids"]))
        self.assertIsNotNone(rec["verdict"]);self.assertTrue(rec["rollback"]);s.budget.check()
