import unittest
import torch
from native_contextual_engrams import ContextualSession
from contextual_engrams import FALLBACK
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot


def owner(seed=481):
    o=CorticalSynapticMesh(2,12,seed=seed,connections_per_source=2,learning_rate=.035)
    o.zone_targets[0,:4]=torch.tensor([4,5])
    o.zone_targets[1,8]=torch.tensor([6,7])
    o.zone_targets[1,9]=torch.tensor([10,11])
    return o


def chem(t):
    return MeshChemicalSnapshot(t,"awake",{"ach":.6,"p_release":1.,
                                "da_phasic":.5,"nmda_gain":1.},
                                torch.tensor([[.95,.015,.1],[.95,.015,.1]]))


def episode(s,marker,credit):
    s.start_episode()
    sp=torch.zeros(2,1,12)
    if marker is not None:sp[1,0,marker]=1.
    s.step(sp,torch.ones(2),chem(s.next_tick))
    sp.zero_()
    for _ in range(2):s.step(sp,torch.ones(2),chem(s.next_tick))
    d=s.bind_context()
    sp[0,0,1]=1.
    s.step(sp,torch.ones(2),chem(s.next_tick))
    sp.zero_()
    c=chem(s.next_tick);s.step(sp,torch.ones(2),c)
    r=s.reward(credit,c.plasticity_at(c.tick_id))
    return d,r


class NativeContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_exact_sparse_dense_native_and_context_isolation(self):
        o=owner()
        a=ContextualSession(o,"context_dense")
        b=ContextualSession(o,"context_sparse")
        credit=torch.zeros(12);credit[4]=1.;credit[5]=-1.
        old=None
        for i,marker in enumerate((8,9,8,9,8,9,8,9)):
            x,y=episode(a,marker,credit if marker==8 else -credit)
            p,q=episode(b,marker,credit if marker==8 else -credit)
            self.assertEqual(x,p);self.assertEqual(y.working_sha256,q.working_sha256)
            self.assertEqual(y.native.actual_l2,q.native.actual_l2)
            if i==4:old=b.store.materialize(0).copy()
            if i==5:
                import numpy as np
                np.testing.assert_array_equal(old,b.store.materialize(0))
        self.assertEqual(len(b.contexts.prototypes),2)
        self.assertEqual(b.total_updates,8)
        self.assertEqual(b.logical_steps,40)
        self.assertEqual(o.total_updates,0)
        self.assertLess(b.store.overlay_bytes,a.store.overlay_bytes)

    def test_blind_matches_global_bitwise(self):
        a=ContextualSession(owner(),"global")
        b=ContextualSession(owner(),"context_sparse")
        credit=torch.zeros(12);credit[4]=1;credit[5]=-1
        for i in range(6):
            _,x=episode(a,None,credit if i%2 else -credit)
            d,y=episode(b,None,credit if i%2 else -credit)
            self.assertEqual(d.bank,FALLBACK);self.assertEqual(d.reason,"silent")
            self.assertEqual(x.working_sha256,y.working_sha256)
        self.assertEqual(len(b.contexts.prototypes),0)

    def test_silent_boundary_and_detached_eval(self):
        s=ContextualSession(owner(),"context_sparse")
        s.start_episode()
        with self.assertRaises(ValueError):s.bind_context()
        sp=torch.zeros(2,1,12);sp[1,0,8]=1.
        s.step(sp,torch.ones(2),chem(s.next_tick))
        with self.assertRaises(ValueError):s.bind_context()
        sp.zero_();s.step(sp,torch.ones(2),chem(s.next_tick))
        s.bind_context()
        with self.assertRaises(ValueError):s.bind_context()
        credit=torch.zeros(12);credit[4]=1;credit[5]=-1
        c=chem(s.next_tick);sp[0,0,1]=1.;s.step(sp,torch.ones(2),c)
        s.reward(credit,c.plasticity_at(c.tick_id))
        digest=s.memory_digest()
        o=s.eval_owner()
        self.assertEqual(s.eval_bind(o).bank,FALLBACK)
        self.assertEqual(s.memory_digest(),digest)
        self.assertEqual(s.total_updates,1)
        with self.assertRaises(ValueError):s.eval_bind(s.native._owner)

    def test_trust_caps_real_native_credit(self):
        s=ContextualSession(owner(),"global_reliable")
        c=torch.zeros(12);c[4]=1;c[5]=-1
        rs=[episode(s,None,x)[1] for x in (c,c,-c,c,-c,-c)]
        self.assertEqual([x.trust for x in rs],["new","consistent","challenge","consistent","challenge","confirmed_change"])
        self.assertAlmostEqual(rs[2].budget,.035*.15)
        self.assertLessEqual(rs[2].native.proposed_mass,rs[2].budget+1e-10)
        self.assertEqual(s.total_updates,6)
