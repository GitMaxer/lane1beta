from dataclasses import replace
import unittest
import numpy as np
from tools.probes.zano_research.adaptive_horizon import HeldMesh,HeldWindow

def window(end=64):
    return HeldWindow(0,end,end,None,True,True,True,"optional_value_only")

class HorizonTests(unittest.TestCase):
    def test_exact_fixed_point(self):
        m=HeldMesh([[0],[1]],[[1.],[1.]],[.3,.5],.7)
        r=m.advise([.3,.5],1,window(),enabled=True)
        self.assertTrue(r.allow)
        self.assertLess(r.linf_bound,1e-10)
    def test_all_future_prefixes_random(self):
        rng=np.random.default_rng(3500)
        for n in (2,8,32):
            for seed in range(25):
                t=rng.integers(0,n,(n,4)); w=np.full((n,4),.25)
                z=rng.uniform(0,1,n); x=rng.uniform(0,2,n)
                m=HeldMesh(t,w,z,rng.uniform(.35,.92))
                x=m.step(x)
                a,b,_=m.envelope(x,32)
                y=x.copy()
                for _ in range(32):
                    y=m.step(y)
                    self.assertLessEqual(np.mean(np.abs(y-x)),a+1e-11)
                    self.assertLessEqual(np.max(np.abs(y-x)),b+1e-11)
    def test_assumed_roundoff_disturbance(self):
        rng=np.random.default_rng(35)
        n=16;m=HeldMesh(rng.integers(0,n,(n,4)),np.full((n,4),.25),
                        rng.uniform(0,.5,n),.92,arithmetic="fp32_assumed")
        x=rng.uniform(0,2,n); a,b,_=m.envelope(x,80); y=x.copy()
        for _ in range(80):
            y=np.clip(m.step(y)+rng.uniform(-1,1,n)*m.eta,0,2)
            self.assertLessEqual(np.mean(np.abs(y-x)),a+1e-11)
            self.assertLessEqual(np.max(np.abs(y-x)),b+1e-11)
    def test_hub_noncontractive_infinity(self):
        n=64;m=HeldMesh(np.zeros((n,1),dtype=int),np.ones((n,1)),np.zeros(n),.92)
        self.assertGreater(m.qinf,1)
        self.assertLess(m.q,1)
        x=np.ones(n);a,b,_=m.envelope(x,64);y=x.copy()
        for _ in range(64):
            y=m.step(y)
            self.assertLessEqual(np.mean(np.abs(y-x)),a+1e-11)
            self.assertLessEqual(np.max(np.abs(y-x)),b+1e-11)
    def test_small_residual_is_not_convergence(self):
        m=HeldMesh([[0]],[[1.]],[0.],.92)
        r=m.advise([.01],1,window(),enabled=True,mean_tol=.001,peak_tol=.001)
        self.assertLess(r.residual_mean_l1,.001)
        self.assertFalse(r.allow)
        self.assertGreater(r.linf_bound,.009)
    def test_event_and_consumers_veto(self):
        m=HeldMesh([[0]],[[1.]],[0.],.7)
        w=window()
        for case,reason in (
            (replace(w,next_event_tick=64),"scheduled_event"),
            (replace(w,held_until=63),"input_boundary"),
            (replace(w,schedule_complete=False),"unknown_event_schedule"),
            (replace(w,topology_held=False),"unsealed_owner"),
            (replace(w,chemistry_held=False),"unsealed_owner"),
            (replace(w,consumer="source"),"physical_or_source_consumer"),
            (replace(w,consumer="eligibility"),"physical_or_source_consumer"),
            (replace(w,consumer="physical"),"physical_or_source_consumer")):
            r=m.advise([0.],1,case,enabled=True)
            self.assertEqual(r.reason,reason)
        self.assertEqual(m.advise([0.],1,w).reason,"disabled")
    def test_horizon_bounds_and_invalid_input(self):
        m=HeldMesh([[0]],[[1.]],[0.],.7)
        self.assertEqual(m.advise([0.],64,window(),enabled=True).reason,"horizon_reached")
        with self.assertRaises(ValueError): m.advise([0.],65,window(),enabled=True)
        with self.assertRaises(ValueError): m.envelope([float("nan")],1)
        with self.assertRaises(ValueError): HeldMesh([[1]],[[1.]],[0.],.7)
        with self.assertRaises(ValueError): HeldMesh([[0]],[[.5]],[0.],.7)
    def test_copy_and_dead_rows(self):
        t=np.array([[0],[1]]); w=np.array([[1.],[0.]]);z=np.array([0.,0.])
        m=HeldMesh(t,w,z,.7); t[:]=1;w[:]=0;z[:]=1
        np.testing.assert_allclose(m.step([1.,1.]),[.7,.595])
    def test_stricter_tolerance_cannot_allow_earlier(self):
        m=HeldMesh([[0]],[[1.]],[0.],.7)
        x=.12
        a=m.advise([x],1,window(),enabled=True,mean_tol=.2,peak_tol=.2)
        b=m.advise([x],1,window(),enabled=True,mean_tol=.01,peak_tol=.01)
        self.assertTrue(a.allow)
        self.assertFalse(b.allow)
if __name__=="__main__": unittest.main()
