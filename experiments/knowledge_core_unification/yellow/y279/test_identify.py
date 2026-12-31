import unittest
import numpy as np
from .identify import Model,evaluate,ANCHORS
class TestHistory(unittest.TestCase):
    def test_linear_history(self):
        r=np.random.default_rng(42);rows=[]
        for split,n in [('fit',12),('val',8),('gaincal',8),('held',8)]:
            for i in range(n):
                z0=r.normal(size=256);z1=r.normal(size=256)
                # Independent temporal component in low rank subspace.
                z0[3:]=0;z1[3:]=0
                for g in (ANCHORS if split in ('fit','val') else (.4,.5,.6,.7)[i%4:i%4+1]):
                    rows.append(dict(split=split,source=f'{split}:{i}',gain=g,z0=z0,z1=z1,z2=z1+g*z0,input=np.zeros(64)))
        a=evaluate(rows);self.assertEqual(a['status'],'exploratory')
        self.assertLess(a['results']['history']['held']['mse'],a['results']['last']['held']['mse'])
        self.assertEqual(evaluate(rows[:-1])['status'],'phase_refused')
    def test_direct_control(self):
        r=np.random.default_rng(23);rows=[]
        for i in range(12):
            z=np.zeros(256);u=r.normal(size=64)
            for g in ANCHORS:
                y=np.r_[u,np.zeros(192)]*g;rows.append(dict(gain=g,z0=z,z1=z,z2=y,input=u))
        m=Model(rows,'identity',.1);np.testing.assert_array_equal(m.read(rows[0]),np.zeros(256))
if __name__=='__main__':unittest.main()
