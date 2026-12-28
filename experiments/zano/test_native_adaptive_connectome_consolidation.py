import unittest
import numpy as np
import torch
from native_adaptive_connectome_consolidation import ConsolidationSession
from native_contextual_topological_engrams import Trial
from contextual_topological_engrams import same
from test_native_recurrent_neurogenesis import owner,ep


def trial(i,ctx=0,marker=True,target=6):
    return Trial((((0,2+ctx,1.5),),(),()) if marker else ((),(),()),ep(i,target=target))


class NativeConsolidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_exact_factoring_preserves_native_growth(self):
        o=owner();a=ConsolidationSession(o,"wave52");b=ConsolidationSession(o,"factorized")
        for i in range(40):
            q=a.train(trial(i,i//20));r=b.train(trial(i,i//20))
            for k in ("uid","decision","feature","structure","witness","motifs","activity","store_sha256","after_sha256"):
                self.assertEqual(q[k],r[k])
        self.assertEqual(a.edits,b.edits);self.assertGreater(a.edits,0)
        self.assertEqual(a.store.digest(),b.store.digest())
        self.assertEqual(o.total_steps,0)
        for ctx in (0,1):
            x,u,_,uid=a.evaluate(trial(100,ctx));y,v,_,vid=b.evaluate(trial(100,ctx))
            np.testing.assert_array_equal(x,y);self.assertEqual((u,uid),(v,vid))

    def test_consensus_transfer_still_independently_validated(self):
        s=ConsolidationSession(owner(),"consolidated")
        ids={}
        for i in range(40):
            q=s.train(trial(i,i//20))
            if q["uid"]!=-1:ids[i//20]=q["uid"]
        self.assertEqual(len(set(ids.values())),2)
        self.assertTrue(s.consensus.motifs(s.store))
        old={u:s.store.materialize(u) for u in ids.values()}
        fast=[]
        for i in range(40,56):
            q=s.train(trial(i,2))
            if q["structure"] and q["structure"].get("accelerated"):
                fast.append(q["structure"])
        self.assertTrue(fast)
        self.assertTrue(any(x["kind"]=="nominate" and len(x["consensus"])>=2 for x in fast))
        self.assertTrue(any(x["kind"]=="validate" and x["verdict"] and x["verdict"].accepted and x["rollback"] for x in fast))
        self.assertGreater(s.fast_edits,0)
        self.assertTrue(all(same(s.store.materialize(u),img) for u,img in old.items()))
        s.budget.check()

    def test_blind_no_transfer(self):
        s=ConsolidationSession(owner(),"consolidated")
        for i in range(24):
            q=s.train(trial(i,i%3,False,6+i%2));self.assertEqual(q["uid"],-1)
            self.assertIsNone(q["structure"])
        self.assertFalse(s.consensus.motifs(s.store));self.assertEqual(s.fast_nominations,0)
        x,_,_,_=s.evaluate(trial(100,0,False,6));y,_,_,_=s.evaluate(trial(101,1,False,7))
        np.testing.assert_array_equal(x,y)
