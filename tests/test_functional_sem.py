import unittest,tempfile
from pathlib import Path
import numpy as np
from test_adaptive_integration import mesh,tick,train,silence
from test_scco_integration import differences,reduced,schedule
from ziwago.scco import save_memory,load_memory,AdaptiveConfig,ShadowSession
from ziwago.scco.replay import replay_trace
from ziwago.scco.core import Edge

class FunctionalSEMTests(unittest.TestCase):
    def test_invalid_receptors(self):
        for p in (0,.1,1.1,float('nan'),True):
            with self.assertRaises(ValueError):mesh(sem_release_power=p)
    def test_base_identical(self):
        a,b=mesh(),mesh(sem_release_power=.25)
        for i in [0,None,1,None,2,None,3,None]*30:
            self.assertTrue(np.array_equal(tick(a,i,release=.8)[:6],tick(b,i,release=.8)[:6]))
    def test_low_release_recall(self):
        # Base BSSC needs sufficient release too; drive it at .8, with a delayed pair.
        a,b=mesh(),mesh(sem_release_power=.25)
        for m in (a,b):train(m);silence(m)
        for m in (a,b):
            tick(m,0,release=.8,learn=False)
            for _ in range(4):tick(m,release=.8,learn=False)
        self.assertEqual(tick(a,1,release=.8,learn=False)[6],0)
        self.assertEqual(tick(b,1,release=.8,learn=False)[6],1)
    def test_zero_release(self):
        m=mesh(sem_release_power=.25);train(m);silence(m)
        tick(m,0,release=0,learn=False);tick(m,release=0,learn=False)
        self.assertEqual(tick(m,1,release=0,learn=False).sum(),0)
    def test_snapshot_and_checkpoint_identity(self):
        m=mesh(sem_release_power=.25);train(m);before=m.snapshot()
        with m.imagined():train(m,3)
        self.assertEqual(differences(before,m.snapshot()),[])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.json';save_memory(m,p);fresh=mesh(sem_release_power=.25);load_memory(fresh,p)
            self.assertEqual(m.graph(),fresh.graph())
            with self.assertRaises(ValueError):load_memory(mesh(),p)
    def test_no_growth_when_frozen(self):
        m=mesh(sem_release_power=.25)
        for i in (0,None,1,None)*40:tick(m,i,learn=False)
        self.assertEqual(m.graph(),[[]])

    def test_real_host_and_replay(self):
        a=reduced();ta,sa=schedule(a,n=80)
        b=reduced();s=ShadowSession(b,capacity=80,capture_inputs=True,adaptive=AdaptiveConfig(sem_release_power=.25),edges=[Edge(z*64+j,j,3.) for z in range(3) for j in range(52)])
        tb,sb=schedule(b,s,n=80)
        self.assertEqual(differences(ta,tb),[]);self.assertEqual(differences(sa,sb),[]);self.assertTrue(s.enabled,s.error)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trace.npz';s.export_trace(p);r=replay_trace(p);self.assertTrue(r['exact']);self.assertEqual(r['ticks'],80)
    def test_future_branch_cannot_modify_saved_prediction(self):
        m=mesh(sem_release_power=.25);train(m);silence(m);tick(m,0,learn=False)
        state=m.snapshot();first=[]
        for later in (2,3):
            with m.imagined():
                f=tick(m,1,learn=False).copy();tick(m,later,learn=False);first.append(f)
            self.assertEqual(differences(state,m.snapshot()),[])
        self.assertTrue(np.array_equal(first[0],first[1]))
