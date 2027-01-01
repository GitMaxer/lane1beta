import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .native_phasor_availability import (boundary_input,scoped_availability,pulse,availability,lock_selection,
                                         FACTORS,ARMS,key)
from .native_phasor_transport import ANGLE,construct,pack

class DummyCortex:
    def __init__(self):self.calls=0
    def step(self,x,*args,**kwargs):
        self.calls+=1
        return SimpleNamespace(zone_event_frames=(SimpleNamespace(router_input=x.detach().clone()),))
class TestAvailability(unittest.TestCase):
    def test_matched_local_factor_angle(self):
        rng=np.random.default_rng(42)
        for f in FACTORS:
            x=rng.normal(size=64)*.1;z=rng.normal(size=64);y=boundary_input(x,z,f)
            self.assertAlmostEqual(np.linalg.norm(y),f*np.linalg.norm(x),places=12)
            self.assertAlmostEqual(float(np.arccos(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))),ANGLE,places=12)
            np.testing.assert_array_equal(boundary_input(x,None,f),f*x)
        with self.assertRaises(ValueError):boundary_input(np.ones(64),None,.6)
    def test_scoped_actual_instance(self):
        a,b=DummyCortex(),DummyCortex();core=SimpleNamespace(moe_cortex=a);orig=DummyCortex.step
        x=torch.arange(1,65,dtype=torch.float32)*.001;z=np.zeros(64);z[1::2]=1
        with scoped_availability(core) as s:
            s.update(armed=True,pulse=z,factor=.5,calls=0,record=None)
            q=b.step(x);self.assertTrue(torch.equal(q.zone_event_frames[0].router_input,x))
            q=a.step(x,learn=False,organism_context={"learning_enabled":False})
            self.assertTrue(s["record"]["exact_router_pin"])
            self.assertAlmostEqual(s["record"]["router_norm"],.5*s["record"]["relay_norm"],places=7)
            self.assertAlmostEqual(s["record"]["actual_angle"],ANGLE,places=6)
        self.assertIs(DummyCortex.step,orig)
    def test_refuse_plastic(self):
        a=DummyCortex();core=SimpleNamespace(moe_cortex=a)
        with scoped_availability(core) as s:
            s.update(armed=True,pulse=None,calls=0,record=None)
            with self.assertRaises(RuntimeError):a.step(torch.ones(64),learn=True,organism_context={"learning_enabled":True})
        self.assertEqual(a.calls,0)
    def test_rotation_assigned_original_bin(self):
        rng=np.random.default_rng(3);s,x,anchor,b=construct(rng.normal(size=64),rng.normal(size=64),1)
        row={"schedules":s}
        for t in range(4):
            for shift in range(4):
                z=pulse(row,"AB",t,shift)
                np.testing.assert_array_equal(z[::2]!=0,s["AB"][(t+shift)%4]!=0)
    def test_availability_lock_without_held(self):
        rng=np.random.default_rng(10);rows=[]
        for split in ("fit","cal","held"):
            r={"split":split}
            if split!="held":
                r["ladder"]={}
                for f in FACTORS:
                    r["ladder"][key(f)]={}
                    for arm in ARMS:
                        # Synthetic unit test, not evidence: .5 has two usable
                        # bins; .25 silent, all else one saturated bin.
                        ratios=([.2,.3,0.,0.] if f==.5 else [0.,0.,0.,0.] if f==.25 else [0.,.95,0.,0.])
                        r["ladder"][key(f)][arm]={"records":[dict(spike_count=q*100,neuron_count=100,router=pack(rng.normal(size=64))) for q in ratios]}
            rows.append(r)
        s=lock_selection(rows);self.assertEqual(s["chosen_factor"],.5);self.assertTrue(s["qualified_multi_bin"])
        self.assertFalse(s["opportunity_trigger"])
        rows[-1]["ladder"]={"leak":1}
        with self.assertRaises(RuntimeError):lock_selection(rows)
    def test_single_bin_opportunity_trigger(self):
        rng=np.random.default_rng(12);rows=[]
        for split in ("fit","cal","held"):
            r={"split":split}
            if split!="held":
                r["ladder"]={key(f):{a:{"records":[dict(spike_count=70 if t==1 else 0,neuron_count=100,router=pack(rng.normal(size=64))) for t in range(4)]} for a in ARMS} for f in FACTORS}
            rows.append(r)
        s=lock_selection(rows);self.assertFalse(s["qualified_multi_bin"]);self.assertTrue(s["opportunity_trigger"]);self.assertEqual(s["opportunity_tick"],1)
if __name__=="__main__":unittest.main()
