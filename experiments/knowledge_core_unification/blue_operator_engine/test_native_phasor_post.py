import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .native_phasor_post import tangent,scoped_cortical_boundary,pulse_for,supplied_for,replay_equal,ARMS
from .native_phasor_transport import ANGLE,construct,pack

class DummyCortex:
    def __init__(self):self.calls=0
    def step(self,x,*args,**kw):
        self.calls+=1
        return SimpleNamespace(zone_event_frames=(SimpleNamespace(router_input=x.detach().clone()),))
class TestPostPhase(unittest.TestCase):
    def test_tangent_norm_angle(self):
        r=np.random.default_rng(42)
        for _ in range(10):
            x=r.normal(size=64)*r.uniform(.02,1);z=r.normal(size=64);y=tangent(x,z)
            self.assertAlmostEqual(np.linalg.norm(x),np.linalg.norm(y),places=12)
            self.assertAlmostEqual(float(np.arccos(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))),ANGLE,places=12)
    def test_refuse_degenerate(self):
        with self.assertRaises(ValueError):tangent(np.zeros(64),np.ones(64))
        with self.assertRaises(ValueError):tangent(np.ones(64),np.ones(64))
    def test_scoped_exact_owner(self):
        a,b=DummyCortex(),DummyCortex();core=SimpleNamespace(moe_cortex=a);orig=DummyCortex.step
        x=torch.arange(1,65,dtype=torch.float32)*.001;z=np.zeros(64);z[1::2]=1
        with scoped_cortical_boundary(core) as s:
            s.update(armed=True,pulse=z,calls=0,record=None)
            q=b.step(x);self.assertTrue(torch.equal(q.zone_event_frames[0].router_input,x))
            q=a.step(x,learn=False,organism_context={"learning_enabled":False})
            self.assertEqual(s["calls"],1);self.assertTrue(s["record"]["exact_router_pin"])
            self.assertAlmostEqual(s["record"]["actual_angle"],ANGLE,places=6)
            self.assertFalse(torch.equal(q.zone_event_frames[0].router_input,x))
            with self.assertRaises(RuntimeError):a.step(x,learn=False,organism_context={"learning_enabled":False})
        self.assertIs(DummyCortex.step,orig)
    def test_scoped_refuse_plastic(self):
        a=DummyCortex();core=SimpleNamespace(moe_cortex=a);x=torch.ones(64)
        with scoped_cortical_boundary(core) as s:
            s.update(armed=True,pulse=None,calls=0,record=None)
            with self.assertRaises(RuntimeError):a.step(x,learn=True,organism_context={"learning_enabled":True})
        self.assertEqual(a.calls,0)
    def test_public_and_internal_arm_separation(self):
        rng=np.random.default_rng(7);s,x,anchor,b=construct(rng.normal(size=64),rng.normal(size=64),1)
        row=dict(schedules={k:v.tolist() for k,v in s.items()},stimuli={k:v.tolist() for k,v in x.items()},anchor=anchor)
        for a in ARMS:
            for t in range(4):
                v=supplied_for(row,a,t)
                self.assertAlmostEqual(np.linalg.norm(v),1.,places=6)
                if a.startswith("post_"):
                    np.testing.assert_array_equal(v,anchor.astype(np.float32))
                    z=pulse_for(row,a,t);self.assertAlmostEqual(np.linalg.norm(z),1.,places=12)
                    self.assertTrue(np.all(z[1::2]==0))
        self.assertFalse(np.array_equal(supplied_for(row,"pre_AB",0),anchor.astype(np.float32)))
    def test_replay_check(self):
        r={k:pack(np.arange(4)) for k in ("input","relay","router","spikes","combined","mesh","atp","ado")}
        r.update(physical_tick=1,cortical_tick=1);q=r.copy();q["latency_ns"]=99
        self.assertTrue(replay_equal([r],[q]))
        q["router"]=pack(np.arange(4)+1);self.assertFalse(replay_equal([r],[q]))
if __name__=="__main__":unittest.main()
