import unittest
import torch
from native_metaplasticity import AdaptiveCreditSession
from native_plasticity_credit import NativeCreditSession
from metaplasticity import MetaPolicy
from test_native_plasticity_credit import chem
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot


def drive(s,source=1,good=True):
    s.reset_episode()
    for i in range(7):
        sp=torch.zeros(2,1,8)
        sp[0,0,source if i==0 else 6]=.9 if i==0 else .7
        low=(i!=0) if good else (i==0)
        state=torch.tensor([[.4,.25,.5] if low else [.95,.01,.1],[.95,.01,.1]])
        c=MeshChemicalSnapshot(s.next_tick,"awake",
            {"ach":.6,"p_release":1.,"da_phasic":.3,"nmda_gain":1.2},state)
        s.step(sp,torch.ones(2),c)
    return c.plasticity_at(c.tick_id)


class NativeMetaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_history_matches_native_wave46_and_probes_do_not_mutate_owner(self):
        o=CorticalSynapticMesh(2,8,seed=47)
        a=AdaptiveCreditSession(o,"meta_no_protection")
        b=NativeCreditSession(o,"history_budget")
        c=torch.linspace(-1.,1.,8)
        ra=a.reward(c,drive(a))
        rb=b.reward(c,drive(b))
        self.assertEqual(ra.arm,"history")
        self.assertTrue(ra.probe)
        self.assertEqual(ra.probe_calls,1)
        self.assertAlmostEqual(ra.native.proposed_mass,rb.proposed_mass)
        x,y=a.snapshot(),b.snapshot()
        for k in vars(x):
            v,w=getattr(x,k),getattr(y,k)
            self.assertTrue(torch.equal(v,w) if torch.is_tensor(v) else v==w,k)
        self.assertEqual(x.total_steps,7)
        self.assertEqual(x.total_updates,1)
        self.assertEqual(o.total_steps,0)

    def test_context_switch_and_probe_budget(self):
        s=AdaptiveCreditSession(CorticalSynapticMesh(2,8,seed=47),"meta",
                meta=MetaPolicy(probe_interval=1,probes_per_context=2,max_anchors=2))
        c=torch.linspace(-1.,1.,8)
        rs=[]
        for i in range(8):
            sample=drive(s,source=i%3,good=i%2==0)
            rs.append(s.reward(c,sample))
        self.assertEqual([r.context_contrast for r in rs],[1,-1]*4)
        self.assertEqual(sum(r.probe for r in rs),4)
        self.assertEqual(s.probe_calls,sum(r.probe_calls for r in rs))
        self.assertLessEqual(s.probe_calls,12)
        self.assertEqual(s.snapshot().total_steps,56)
        self.assertEqual(s.snapshot().total_updates,8)
        self.assertLessEqual(len(s.anchors),2)
        self.assertLessEqual(len(s.remap.keys),2)

    def test_remap_releases_protection_and_no_double_reward(self):
        s=AdaptiveCreditSession(CorticalSynapticMesh(2,8,seed=47),"history_remap")
        c=torch.linspace(-1.,1.,8)
        r=[]
        for x in (c,-c,-c,-c):
            sample=drive(s)
            r.append(s.reward(x,sample))
            with self.assertRaises(ValueError): s.reward(x,sample)
        self.assertEqual([x.remap for x in r],["new_key","challenge","confirmed_remap","remap_lease"])
        self.assertAlmostEqual(r[1].protection,.03)
        self.assertEqual(r[2].protection,0.)
        self.assertAlmostEqual(r[3].protection,.03)

    def test_fixed_chemical_and_static_protection_controls(self):
        o=CorticalSynapticMesh(2,8,seed=48)
        c=torch.linspace(-1.,1.,8)
        for mode,arm,strength in (("history_chemical_fixed","history_chemical",0.),
                                  ("history_protected_fixed","history",.8),
                                  ("history_soft_fixed","history",.2)):
            s=AdaptiveCreditSession(o,mode)
            r=s.reward(c,drive(s))
            self.assertEqual(r.arm,arm);self.assertEqual(r.protection,strength)
            self.assertFalse(r.probe)
            self.assertEqual(s.snapshot().total_updates,1)
            self.assertLessEqual(r.native.proposed_mass,.035000001)
