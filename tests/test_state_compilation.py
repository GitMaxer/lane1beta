import unittest
import numpy as np
from ziwago.scco.state_compilation import select_sources,receptor_reserve
from ziwago.scco.chemistry import Actuation
from ziwago.scco.core import Config
from ziwago.scco.shadow_bridge import ShadowMesh

class StateCompilationTests(unittest.TestCase):
    def test_equal_budget_and_stability(self):
        x=np.zeros((12,2,4),np.uint8);x[:6,:,0]=1;x[::3,:,1]=1;x[::4,:,2]=1
        r=np.tile(np.linspace(.1,1,12)[:,None],(1,2))
        a=select_sources(x,r,2,mode='variance');b=select_sources(x,r,2,mode='stable')
        self.assertEqual(a.sources,(0,4));self.assertEqual(b.sources,(1,5));self.assertEqual(a.quotas,b.quotas)
        es,z=b.wiring(4,4);self.assertEqual(len(es),2);self.assertEqual([e.weight for e in es],[3.,3.]);self.assertEqual(z[:2].tolist(),[0,1])
    def test_reserve_bounds_and_nonmutation(self):
        r=np.linspace(0,1,101);th=np.ones(101)*1.2;a=Actuation(17,r,np.ones(101),np.ones(101),np.ones(101),th)
        b=receptor_reserve(a);self.assertEqual(b.tick,17);self.assertTrue(np.all(b.release>=r));self.assertTrue(np.all(b.release<=np.minimum(1,2.5*r)));self.assertEqual(b.release[0],0);self.assertEqual(b.release[-1],1);self.assertTrue(np.allclose(b.release[20],.44));np.testing.assert_array_equal(a.release,r);np.testing.assert_array_equal(b.threshold,th)
        self.assertFalse(b.release.flags.writeable);self.assertFalse(np.shares_memory(b.threshold,th))
    def test_reserve_physical_compiler(self):
        cfg=Config(zones=1,sources_per_zone=2,populations=2);p=select_sources(np.array([[[1,0]],[[0,1]],[[1,0]],[[0,1]]]),np.full((4,1),.2),2)
        es,z=p.wiring(2,2);a=ShadowMesh(cfg,es,stream_ids=('s',),population_zones=z);b=ShadowMesh(cfg,es,stream_ids=('s',),population_zones=z)
        q=Actuation(0,np.array([.2]),*[np.ones(1) for _ in range(4)]);x=np.array([[[1,0]]]);np.testing.assert_array_equal(a.step(x,q,stream_ids=('s',)).activity,[[0,0]]);np.testing.assert_array_equal(b.step(x,receptor_reserve(q),stream_ids=('s',)).activity,[[1,0]])
        q=Actuation(1,np.zeros(1),*[np.ones(1) for _ in range(4)]);np.testing.assert_array_equal(b.step(x,receptor_reserve(q),stream_ids=('s',)).activity,[[0,0]])
    def test_reserve_does_not_bypass_limits(self):
        from ziwago.scco.core import Edge
        for r,expected in [(0.,0),(.05,0),(.10,0),(.20,1),(.8,1)]:
            m=ShadowMesh(Config(zones=1,sources_per_zone=1,populations=1),[Edge(0,0,3.)],stream_ids=('s',))
            a=Actuation(0,np.array([r]),*[np.ones(1) for _ in range(4)])
            self.assertEqual(int(m.step(np.ones((1,1,1)),receptor_reserve(a),stream_ids=('s',)).activity[0,0]),expected)
            if expected:
                a=Actuation(1,np.array([r]),*[np.ones(1) for _ in range(4)])
                self.assertEqual(int(m.step(np.ones((1,1,1)),receptor_reserve(a),stream_ids=('s',)).activity[0,0]),0)
    def test_invalid_inputs(self):
        x=np.zeros((6,2,3));r=np.ones((6,2))
        for kwargs in ({'ports':1},{'ports':7},{'ports':2,'bands':1},{'ports':2,'mode':'x'}):
            with self.assertRaises(ValueError):select_sources(x,r,**kwargs)
        q=Actuation(0,np.array([np.nan]),*[np.ones(1) for _ in range(4)])
        with self.assertRaises(ValueError):receptor_reserve(q)
        q=Actuation(0,np.ones(1),*[np.ones(1) for _ in range(4)])
        with self.assertRaises(ValueError):receptor_reserve(q,gain_cap=4)
