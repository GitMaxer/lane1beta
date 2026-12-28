import unittest
import numpy as np
import torch
from native_contextual_topological_engrams import TopologicalSession,Trial,BoundarySample,replay_suffix
from recurrent_neurogenesis import Nomination,make_edit,install
from contextual_topological_engrams import PrefixCone,same
from test_native_recurrent_neurogenesis import owner,ep


def trial(i,ctx=0,marker=True):
    return Trial((((0,2+ctx,1.5),),(),()) if marker else ((),(),()),ep(i,target=6+ctx))


class NativeTopologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_context_switch_sparse_dense_native_parity(self):
        original=owner();a=TopologicalSession(original,block=4);b=TopologicalSession(original,"topology_dense",block=4)
        ids={}
        for i in range(24):
            ctx=(i//12)%2
            q=a.train(trial(i,ctx));r=b.train(trial(i,ctx))
            for key in ("uid","decision","feature","structure","activity","store_sha256","after_sha256"):
                self.assertEqual(q[key],r[key])
            if q["uid"]!=-1:ids[ctx]=q["uid"]
            if i==11:old_image=a.store.materialize(ids[0])
        self.assertEqual(len(set(ids.values())),2)
        self.assertTrue(same(old_image,a.store.materialize(ids[0])))
        self.assertEqual(a.store.digest(),b.store.digest())
        self.assertEqual(original.total_steps,0)
        self.assertGreater(a.edits,0)
        self.assertGreater(a.prefix_ticks,0)
        for ctx in (0,1):
            x,u,d,uid=a.evaluate(trial(100,ctx))
            y,v,e,vid=b.evaluate(trial(100,ctx))
            np.testing.assert_array_equal(x,y);self.assertEqual((u,uid),(v,vid))
        self.assertEqual(a.store.digest(),b.store.digest())

    def test_exact_proof_must_include_prefix_activity(self):
        s=TopologicalSession(owner(),block=4);o=s.owner
        t,w,g=s.graph();n=Nomination(0,6,0,0,0,"birth",1.,3,1.,0)
        e=make_edit(t,w,g,n);c=PrefixCone(t,w,g,o.zone_targets.numpy(),o.zone_connection_weights.numpy(),e)
        from dataclasses import replace
        p=replace(ep(1),pulses=((),(),()))
        state=(1.,0.,0.,0.,0.,0.,0.,0.)
        self.assertTrue(c.from_state(1,p.pulses,p.credit,(0.,)*8).no_credit_influence)
        self.assertFalse(c.from_state(1,p.pulses,p.credit,state).no_credit_influence)
        a=s.native.snapshot();b=s.native.snapshot()
        install(b.recurrent_targets.numpy(),b.recurrent_connection_weights.numpy(),g.copy(),e)
        off=replay_suffix(a,BoundarySample(p,state))[1];on=replay_suffix(b,BoundarySample(p,state))[1]
        self.assertGreater(on,off)

    def test_identical_absent_prefix_cannot_route_teacher(self):
        s=TopologicalSession(owner(),block=4)
        for i in range(16):
            q=s.train(trial(i,i%2,False));self.assertEqual(q["uid"],-1)
            self.assertIsNone(q["structure"])
        self.assertEqual(s.edits,0)
        x,_,_,u=s.evaluate(trial(100,0,False));y,_,_,v=s.evaluate(trial(101,1,False))
        np.testing.assert_array_equal(x,y);self.assertEqual((u,v),(-1,-1))
