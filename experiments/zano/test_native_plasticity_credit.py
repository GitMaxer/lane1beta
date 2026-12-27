import unittest
import torch
from copy import deepcopy
from native_plasticity_credit import NativeCreditSession
from plasticity_credit import MODES, CreditPolicy
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot


def chem(t, z=2):
    return MeshChemicalSnapshot(t, "awake", {"ach":.8, "p_release":1.,
                                "da_phasic":.3, "nmda_gain":1.4},
                                torch.tensor([[.9,.02,.1],[.5,.1,.4]][:z]))


class NativeCreditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_raw_matches_native_tick_chemical_learning(self):
        owner = CorticalSynapticMesh(2, 8, seed=7)
        native = deepcopy(owner)
        s = NativeCreditSession(owner, "native_raw")
        for t in range(4):
            sp = torch.ones(2,1,8)*(.2+.1*t)
            c = chem(t)
            a = native.integrate(sp,torch.ones(2),c,t)
            b = s.step(sp,torch.ones(2),c)
            self.assertTrue(torch.equal(a.activity,b.activity))
        credit = torch.linspace(-1.,1.,8)
        sample = chem(3).plasticity_at(3)
        native.learn(credit[None], eligibility_by_tick=(native.eligibility.clone(),),
                     recurrent_eligibility_by_tick=(native.recurrent_eligibility.clone(),),
                     plasticity_by_tick=(sample,))
        receipt = s.reward(credit,sample)
        snap = s.snapshot()
        for name in vars(native):
            a,b = getattr(native,name),getattr(snap,name)
            self.assertTrue(torch.equal(a,b) if torch.is_tensor(a) else a==b,name)
        self.assertEqual(owner.last_tick_id,-1)
        self.assertEqual(owner.total_updates,0)
        self.assertEqual(receipt.actual_l2,native.last_update_norm)

    def test_all_modes_budget_and_vacancies(self):
        o = CorticalSynapticMesh(2,8,seed=10)
        o.zone_connection_weights[0,0,0] = 0.
        o.zone_connection_weights[0,0] /= o.zone_connection_weights[0,0].sum()
        o.recurrent_connection_weights[0].zero_()
        for mode in MODES:
            s = NativeCreditSession(o,mode,CreditPolicy(budget=.01))
            for t in range(4):
                s.step(torch.ones(2,1,8)*.6,torch.ones(2),chem(t))
            r = s.reward(torch.linspace(-1.,1.,8),chem(3).plasticity_at(3))
            if mode != "native_raw": self.assertLessEqual(r.proposed_mass,.01000001)
            self.assertGreater(r.actual_l1,0.)
            snap = s.snapshot()
            for a,b in ((o.zone_connection_weights,snap.zone_connection_weights),
                        (o.recurrent_connection_weights,snap.recurrent_connection_weights)):
                self.assertTrue(torch.equal(a>0,b>0))
            with self.assertRaises(ValueError):
                s.reward(torch.ones(8),chem(3).plasticity_at(3))
            s.reset_episode()
            self.assertEqual(s.next_tick,4)
            self.assertTrue(torch.all(s.snapshot().eligibility==0))

    def test_bad_ticks_topology_and_owner_guard(self):
        o = CorticalSynapticMesh(2,8,seed=10)
        s = NativeCreditSession(o)
        with self.assertRaises(ValueError):
            s.step(torch.ones(2,1,8),torch.ones(2),chem(1))
        s.step(torch.ones(2,1,8),torch.ones(2),chem(0))
        with self.assertRaises(ValueError):
            s.reward(torch.ones(8),chem(1).plasticity_at(1))
        with self.assertRaises(ValueError):
            NativeCreditSession(s.snapshot())
        s._owner.zone_targets[0,0,0] = (s._owner.zone_targets[0,0,0]+1)%8
        with self.assertRaises(ValueError): s.snapshot()

    def test_no_credit_no_mutation_and_eval_isolation(self):
        o = CorticalSynapticMesh(2,8,seed=15)
        s = NativeCreditSession(o)
        s.step(torch.ones(2,1,8),torch.ones(2),chem(0))
        snap = s.snapshot()
        snap.zone_connection_weights.zero_()
        r = s.reward(torch.zeros(8),chem(0).plasticity_at(0))
        self.assertEqual(r.actual_l1,0.)
        self.assertEqual(s.snapshot().total_updates,0)
        self.assertTrue(torch.equal(s.snapshot().zone_connection_weights,o.zone_connection_weights))
