import unittest
import numpy as np
from plasticity_credit import CreditRouter, CreditPolicy
from metaplasticity import (ARMS, Context, MetaPolicy, MetaArbiter, RemapMemory,
                            SharedTraceRouter)
from test_plasticity_credit import fixture,values,GAIN,CREDIT


class MetaTests(unittest.TestCase):
    def test_shared_bank_matches_wave46_arms(self):
        for arm,old in (("history","history_budget"),("dual","dual"),("dual_chemical","dual_chemical")):
            base=fixture(old)
            a=SharedTraceRouter(base.targets,base.masks)
            for i in range(12):
                tr=values(a,np.float32(.85)**i + np.float32(i%3)*.1)
                for r in (base,a): r.observe(i,tr,GAIN if i%2 else GAIN[::-1].copy())
            a.configure(arm,0.)
            p=a.propose(CREDIT,.035,1.,1.4)
            q=base.propose(CREDIT,.035,1.,1.4)
            for x,y in zip(p.traces,q.traces): np.testing.assert_array_equal(x,y)
            self.assertAlmostEqual(p.scale,q.scale)
            self.assertAlmostEqual(p.proposed_mass,q.proposed_mass)
            a.settle(values(a,0.))

    def test_history_chemistry_event_time_and_bounded_bytes(self):
        base=fixture()
        r=SharedTraceRouter(base.targets,base.masks)
        size=r.retained_bytes
        for i in range(100):
            r.observe(i,values(r,np.float32(.85)**i),GAIN if i==0 else GAIN[::-1].copy())
        r.configure("history_chemical",0.)
        p=r.propose(CREDIT,.035,1.,1.)
        self.assertGreater(p.traces[0][0,1,0],2*p.traces[0][1,1,0])
        self.assertEqual(p.traces[0][0,0,1],0.)
        self.assertEqual(r.retained_bytes,size)
        self.assertLessEqual(p.proposed_mass,.035000001)
        r.settle(values(r,0.))
        r.reset_episode()
        self.assertEqual(r.last_tick,99)
        self.assertIsNone(r.arm)
        self.assertFalse(any(np.any(x) for x in r.chem_history))

    def test_measured_selection_no_future_no_unprobed_feedback(self):
        p=MetaPolicy(probe_interval=1,min_samples=2,refresh_interval=64)
        a=MetaArbiter(p)
        c=Context(True,1)
        seq=[]
        for _ in range(12):
            d=a.choose(c,True)
            seq.append(d.arm)
            self.assertTrue(d.probe)
            a.settle(d,.02 if d.arm=="history_chemical" else .001,0.)
        self.assertEqual(seq[:4],list(ARMS))
        self.assertEqual(a.cells[c].incumbent,"history_chemical")
        d=a.choose(Context(True,-1),True)
        self.assertEqual(d.arm,"history") # no future / cross-context leakage
        a.settle(d,.005)
        d=a.choose(c,False)
        self.assertEqual(d.arm,"history_chemical")
        self.assertFalse(d.probe)
        with self.assertRaises(ValueError): a.settle(d,.03)
        a.settle(d)
        with self.assertRaises(ValueError): a.settle(d)

    def test_probe_cap_neutral_and_retention_penalty(self):
        p=MetaPolicy(probe_interval=1,probes_per_context=5,min_samples=1)
        a=MetaArbiter(p)
        c=Context(False,0)
        for _ in range(30):
            d=a.choose(c,True)
            self.assertIn(d.arm,ARMS[:2])
            if d.probe:
                a.settle(d,.02,-.05 if d.arm=="dual" else 0.)
            else: a.settle(d)
        self.assertEqual(a.cells[c].probes,5)
        self.assertEqual(a.cells[c].incumbent,"history")
        self.assertGreater(a.cells[c].risk,0.)

    def test_remap_requires_consistent_challenge_and_is_bounded(self):
        p=MetaPolicy(max_anchors=2,remap_confirm=2)
        r=RemapMemory(p)
        self.assertEqual(r.assess(0,CREDIT,.5),(.5,"new_key"))
        self.assertEqual(r.assess(0,-CREDIT,.5),(.075,"challenge"))
        self.assertEqual(r.assess(0,CREDIT,.5),(.5,"consistent"))
        self.assertEqual(r.assess(0,-CREDIT,.5),(.075,"challenge"))
        self.assertEqual(r.assess(0,-CREDIT,.5),(0.,"confirmed_remap"))
        self.assertEqual(r.assess(0,-CREDIT,.5),(.075,"remap_lease"))
        self.assertEqual(r.assess(0,-CREDIT,.5),(.075,"remap_lease"))
        self.assertEqual(r.assess(0,-CREDIT,.5),(.5,"consistent"))
        r.assess(1,CREDIT,.5);r.assess(2,CREDIT,.5)
        self.assertEqual(list(r.keys),[1,2])
        self.assertEqual(r.assess(None,CREDIT,.5),(.5,"unkeyed"))

    def test_invalid_order_zero_credit_and_policy(self):
        b=fixture();r=SharedTraceRouter(b.targets,b.masks)
        with self.assertRaises(ValueError): r.configure("history",0.)
        r.observe(0,values(r,1.),GAIN)
        r.configure("history",.4)
        with self.assertRaises(ValueError): r.observe(1,values(r,1.),GAIN)
        with self.assertRaises(ValueError): r.configure("dual",0.)
        p=r.propose(CREDIT*0,.035,1.,1.)
        self.assertEqual(p.scale,0.)
        r.settle(values(r,0.))
        with self.assertRaises(ValueError): MetaPolicy(probe_interval=0)
        with self.assertRaises(ValueError): MetaPolicy(base_protection=.9)
