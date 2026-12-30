import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from recurrent_neurogenesis import GrowthPolicy,Nomination,make_edit
from predictive_structural_intelligence import (PredictivePolicy,CausalCone,ValuePredictor,
    RetentionArchive,retention_veto,sensory_key)


def fixture():
    # 0->1->2, candidate replaces 0's slot to reach 4. 3 is isolated.
    t=np.array([[0,1],[1,2],[2,2],[3,3],[4,4]],np.int64)
    w=np.array([[.25,.75],[.5,.5],[.5,.5],[.5,.5],[.5,.5]],np.float32)
    g=np.zeros_like(t)
    z=np.broadcast_to(np.arange(5,dtype=np.int64)[None,:,None],(1,5,2)).copy()
    zw=np.full((1,5,2),.5,np.float32)
    n=Nomination(0,4,0,0,0,"replace",1.,3,1.,2)
    return t,w,g,z,zw,make_edit(t,w,g,n)


def e(i,s,target,n=3):
    c=[0.]*5;c[target]=1.
    return SimpleNamespace(episode_id=i,pulses=(((0,s,1.),),)+((),)*(n-1),credit=tuple(c))


class PredictionTests(unittest.TestCase):
    def test_isolated_source_proves_zero(self):
        c=CausalCone(*fixture())
        a=e(0,3,4)
        q=c.classify(a.episode_id,a.pulses,a.credit)
        self.assertTrue(q.no_credit_influence)
        self.assertEqual(q.final_possible_difference,())

    def test_reachable_source_and_delayed_credit_cone(self):
        c=CausalCone(*fixture())
        q=e(0,0,4,2);self.assertFalse(c.classify(0,q.pulses,q.credit).no_credit_influence)
        q=e(0,0,2,2);self.assertTrue(c.classify(0,q.pulses,q.credit).no_credit_influence)
        q=e(0,0,2,3);self.assertFalse(c.classify(0,q.pulses,q.credit).no_credit_influence)

    def test_zone_projection_not_input_coordinate(self):
        t,w,g,z,zw,ed=fixture()
        z[0,3]=0
        cone=CausalCone(t,w,g,z,zw,ed)
        a=e(0,3,4)
        self.assertFalse(cone.classify(0,a.pulses,a.credit).no_credit_influence)

    def test_stale_cone_refused(self):
        t,w,g,z,zw,ed=fixture();w[0,0]+=.01;w[0,1]-=.01
        with self.assertRaises(ValueError):CausalCone(t,w,g,z,zw,ed)

    def test_forecast_cost_and_causal_calibration(self):
        t,w,g,z,zw,ed=fixture();cone=CausalCone(t,w,g,z,zw,ed)
        m=ValuePredictor()
        x=e(0,0,4);y=e(1,3,4)
        q=m.forecast(ed,cone,((x,(1,0,0,0,0)),(y,(0,0,0,1,0))))
        self.assertEqual(q.predicted_ticks,6);self.assertEqual(q.certified_zero,1)
        self.assertGreater(q.raw_gain,0)
        m.settle(q,q.raw_gain*2)
        self.assertGreater(m.scale["replace"],1.)
        self.assertEqual(m.samples["replace"],1)

    def test_retention_selects_only_disjoint_past_keys(self):
        p=replace(PredictivePolicy(),archive_keys=2)
        a=RetentionArchive(p)
        a.observe(e(0,0,4),.1);a.observe(e(1,1,4),.1)
        a.observe(e(2,2,4),.1)
        self.assertEqual(a.evictions,1)
        old,overlap=a.select(2,(e(3,2,3),))
        self.assertEqual([x.episode.episode_id for x in old],[1]);self.assertEqual(overlap,1)
        self.assertEqual(sensory_key(e(3,2,3)),sensory_key(e(2,2,4)))
        self.assertTrue(retention_veto((.1,),(.05,),p))
        self.assertFalse(retention_veto((.01,),(-.1,),p))
        with self.assertRaises(ValueError):a.observe(e(2,2,4),.2)
