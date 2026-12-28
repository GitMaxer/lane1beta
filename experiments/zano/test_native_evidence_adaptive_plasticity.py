import unittest
import numpy as np
import torch
from native_evidence_adaptive_plasticity import EvidenceSession
from evidence_adaptive_plasticity import EvidencePolicy
from test_native_adaptive_connectome_consolidation import trial
from test_native_recurrent_neurogenesis import owner


class NativeEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_indexed_fixed_native_exact_parity(self):
        o=owner();a=EvidenceSession(o,"fixed_reference");b=EvidenceSession(o,"fixed_indexed")
        for i in range(48):
            x=a.train(trial(i,i//24));y=b.train(trial(i,i//24))
            for k in ("uid","decision","feature","structure","witness","motifs","activity","store_sha256","after_sha256"):
                self.assertEqual(x[k],y[k])
        self.assertGreater(a.edits,0);self.assertEqual(a.edits,b.edits)
        self.assertGreater(b.store.contact_reads,0)
        self.assertEqual(a.store.digest(),b.store.digest())
        x,*_=a.evaluate(trial(100,0));y,*_=b.evaluate(trial(100,0));np.testing.assert_array_equal(x,y)

    def test_contiguous_extended_tape_and_native_validation(self):
        s=EvidenceSession(owner(),"coverage")
        nom=None
        for i in range(16):
            q=s.train(trial(i,0,target=6))
            if q["structure"] and q["structure"]["kind"]=="nominate":
                nom=q["structure"]["nomination"];break
        self.assertIsNotNone(nom);self.assertEqual(nom.target,6);cut=i
        for j in range(cut+1,cut+5):
            q=s.train(trial(j,0,target=7))
            self.assertIsNone(q["structure"])
        rec=None
        for j in range(cut+5,cut+17):
            q=s.train(trial(j,0,target=6))
            if q["structure"] and q["structure"]["kind"]=="validate":
                rec=q["structure"];break
        self.assertIsNotNone(rec);self.assertGreaterEqual(rec["validation_span"],6)
        self.assertEqual(rec["ids"],tuple(range(cut+1,j+1)))
        self.assertEqual(rec["coverage"]["status"],"covered")
        self.assertEqual(rec["coverage"]["hits"],2)
        self.assertTrue(rec["rollback"]);self.assertIsNotNone(rec["verdict"])
        self.assertEqual(len(rec["certificates"]),len(rec["ids"]));s.budget.check()

    def test_timeout_does_not_spend_or_edit(self):
        s=EvidenceSession(owner(),"coverage",coverage=EvidencePolicy(4,4))
        for i in range(16):
            q=s.train(trial(i,0,target=6))
            if q["structure"] and q["structure"]["kind"]=="nominate":
                self.assertIsNotNone(q["structure"]["nomination"]);break
        before=s.edits;probe=s.probe_ticks
        for j in range(i+1,i+5):q=s.train(trial(j,0,target=7))
        r=q["structure"];self.assertEqual(r["reason"],"coverage_timeout")
        self.assertEqual(r["actual_ticks"],0);self.assertEqual(s.probe_ticks,probe);self.assertEqual(s.edits,before)
        self.assertIsNone(r["verdict"]);s.budget.check()
