import unittest
import torch
import numpy as np
from native_recurrent_neurogenesis import GrowthSession,Episode,digest
from native_predictive_structural_intelligence import PredictiveSession
from test_native_recurrent_neurogenesis import owner,ep
from recurrent_neurogenesis import make_edit,install
from native_recurrent_neurogenesis import replay


class NativePredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_exact_screen_same_native_graph_and_saves_ticks(self):
        a=GrowthSession(owner(),"causal")
        b=PredictiveSession(owner(),"screen")
        for i in range(4):
            for s in (a,b):s.train(ep(i),nomination_window=True)
        self.assertEqual(a.nominate(),b.nominate())
        for i in range(4,8):
            # Two positive episodes, two isolated population-5 inputs:
            # the changed source 0 is unreachable from 5 in this fixture.
            e=ep(i)
            if i>=6:e=Episode(i,(((0,5,1.5),),(),()),1.,0.,.5,1.,e.credit)
            for s in (a,b):s.train(e,nomination_window=False)
        x=a.validate();y=b.validate()
        self.assertEqual(x["verdict"],y["verdict"])
        self.assertEqual(x["after_sha256"],y["after_sha256"])
        self.assertEqual(x["probe_ticks"],y["probe_ticks"])
        self.assertEqual(y["actual_probe_ticks"],12)
        self.assertEqual(b.proofs,2)
        self.assertTrue(y["rollback_exact"])

    def test_actual_protected_replay_veto(self):
        # Direct unit of retention pairing: an established 0->6 association
        # loses its unique contact when replaced by 0->7. Paired replay on
        # the same pinned native graph proves that older association suffers.
        from recurrent_neurogenesis import GrowthPolicy,Nomination
        from predictive_structural_intelligence import retention_veto
        o=owner(False);o.recurrent_targets[0]=torch.tensor([6,1])
        o.recurrent_connection_weights[0]=torch.tensor([.35,.65])
        s=PredictiveSession(o,"protected",GrowthPolicy())
        n=Nomination(0,7,0,6,0,"replace",1.,3,1.,2)
        ed=make_edit(*s.graph(),n,s.policy)
        old=ep(1,target=6);cert=s._certificates(ed,(old,))
        self.assertFalse(cert[0].no_credit_influence)
        before=digest(s.owner,s.generations)
        a,b,_,ticks=s._paired(ed,(old,),cert)
        self.assertEqual(ticks,6)
        self.assertTrue(retention_veto(a,b))
        self.assertEqual(digest(s.owner,s.generations),before)

    def test_auction_calibrates_only_after_pair(self):
        s=PredictiveSession(owner(),"auction")
        for i in range(4):s.train(ep(i),nomination_window=True)
        n,_=s.nominate();self.assertIsNotNone(n);self.assertIsNotNone(s.forecast)
        self.assertEqual(dict(s.model.scale),{"birth":1.,"replace":1.})
        for i in range(4,8):s.train(ep(i),nomination_window=False)
        q=s.validate()
        self.assertEqual(q["reason"],"accepted")
        self.assertEqual(s.model.samples["birth"],1)
        self.assertEqual(s.budget.probe_ticks,s.actual_probe_ticks)
