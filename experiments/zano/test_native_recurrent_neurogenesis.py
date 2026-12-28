import unittest
import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from recurrent_neurogenesis import GrowthPolicy
from native_recurrent_neurogenesis import GrowthSession,Episode,digest


def owner(free=True):
    o=CorticalSynapticMesh(1,8,seed=50,connections_per_source=2,
                         learning_rate=.035,base_retention=.82)
    o.zone_targets.copy_(torch.arange(8).view(1,8,1).expand(1,8,2))
    # Controlled absent contact 0->6; initially no path reaches 6 from 0
    # because all contacts point to self or population 1.
    for i in range(8):o.recurrent_targets[i]=torch.tensor([i,1])
    o.recurrent_targets[0]=torch.tensor([0,1])
    if free:
        o.recurrent_connection_weights[:,0]=0;o.recurrent_connection_weights[:,1]=1.
    return o


def ep(i,energy=1.,target=6):
    c=np.zeros(8,np.float32);c[6:]=-1;c[target]=1
    return Episode(i,(((0,0,1.5),),(),()),energy,.0,.5,1.,tuple(map(float,c)))


class NativeGrowthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_native_birth_causal_validation_and_identity(self):
        o=owner();s=GrowthSession(o,"causal")
        base=s.eval((ep(100),))[0][1]
        for i in range(4):s.train(ep(i),nomination_window=True)
        n,_=s.nominate();self.assertEqual((n.source,n.target,n.kind),(0,6,"birth"))
        for i in range(4,8):s.train(ep(i),nomination_window=False)
        old_steps=s.owner.total_steps;old_updates=s.owner.total_updates
        r=s.validate()
        self.assertEqual(r["reason"],"accepted");self.assertTrue(r["rollback_exact"])
        self.assertEqual(r["probe_ticks"],24)
        self.assertEqual(s.owner.total_steps,old_steps);self.assertEqual(s.owner.total_updates,old_updates)
        self.assertEqual(s.generations[0,0],1);self.assertEqual(int(s.owner.recurrent_targets[0,0]),6)
        self.assertEqual(float(s.owner.recurrent_eligibility[0].abs().sum()),0.)
        self.assertGreater(s.eval((ep(100),))[0][1],base)
        self.assertEqual(o.total_steps,0);self.assertEqual(int(o.recurrent_targets[0,0]),0)
        # Native tick and credit routing continue on the changed graph.
        s.train(ep(8),nomination_window=True)
        self.assertEqual(s.owner.total_steps,old_steps+3)
        s.native._guard()

    def test_low_energy_does_not_spend_or_change_graph(self):
        s=GrowthSession(owner(),"causal")
        for i in range(4):s.train(ep(i,.10),nomination_window=True)
        s.nominate()
        for i in range(4,8):s.train(ep(i,.10),nomination_window=False)
        before=digest(s.owner,s.generations);r=s.validate()
        self.assertIn(r["reason"],("energy_or_edit_cap","no_candidate"))
        self.assertEqual(digest(s.owner,s.generations),before)
        self.assertEqual(s.budget.probe_ticks,0);self.assertEqual(s.budget.edits,0)

    def test_unrelated_future_credit_rejects_candidate(self):
        s=GrowthSession(owner(),"causal")
        for i in range(4):s.train(ep(i),nomination_window=True)
        s.nominate()
        for i in range(4,8):s.train(ep(i,target=7),nomination_window=False)
        before=digest(s.owner,s.generations);r=s.validate()
        self.assertNotEqual(r["reason"],"accepted")
        self.assertIsNotNone(r["verdict"])
        self.assertTrue(r["rollback_exact"])
        self.assertEqual(digest(s.owner,s.generations),before)
        self.assertEqual(s.budget.probe_ticks,24);self.assertEqual(s.budget.edits,0)
