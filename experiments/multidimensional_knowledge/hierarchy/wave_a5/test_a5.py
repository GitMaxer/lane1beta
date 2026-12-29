import unittest
import numpy as np
from experiment_a5 import *

class A5Test(unittest.TestCase):
    def test_budget_and_partition(self):
        gs=groups();self.assertEqual(private_budget(gs),(38,30,68))
        payload=8*(COMMON*(S.p+1+S.labels)+sum((S.p+1+len(g))*68 for g in gs))
        self.assertLessEqual(payload,MEMORY_BUDGET)
        rg=groups(111);self.assertEqual([len(x)for x in gs],[len(x)for x in rg])
        self.assertEqual(sorted(np.concatenate(rg).tolist()),list(range(S.labels)))
    def test_balanced_axis_energy_measure(self):
        rng=np.random.default_rng(1)
        g=np.eye(S.p+1);c=rng.normal(size=(S.p+1,S.labels))
        counts=np.ones(S.labels)*5;counts[0]=0
        w=balanced_weights(g,c,counts);self.assertEqual(w[0],0.)
        energies=[float(np.linalg.norm(c[:,ids]*w[ids])**2)for ids in calibration_groups()]
        np.testing.assert_allclose(energies,[.7/8]*8+[.2,.1],atol=1e-12)
    def test_private_stage_coordinate_and_protection(self):
        rng=np.random.default_rng(6)
        c=canonical_q(rng.normal(size=(S.p+1,4)))
        old=[];new=[]
        for i in range(len(groups())):
            z=rng.normal(size=(S.p+1,5));z-=c@(c.T@z);q=canonical_q(z)
            old.append(q[:,:3]);new.append(q)
        gs=groups();a=PrivateBank(c,tuple(old),(3,)*len(gs),gs);b=PrivateBank(c,tuple(new),(3,)*len(gs),gs)
        x=rng.random((8,S.p))
        for i in range(len(gs)):
            self.assertTrue(np.array_equal(a.group_code(x,i),b.group_code(x,i)[:,:7]))
        self.assertTrue(all(i==j[:len(i)]for i,j in zip(a.ids[1],b.ids[1])))
        with self.assertRaises(ValueError):a.private[0][0,0]=2
        g=np.eye(S.p+1);cross=rng.normal(size=(S.p+1,S.labels))
        oldmodel=PrivateModel(a,fit_heads(a,g,cross));newmodel=PrivateModel(b,fit_heads(b,g,cross))
        p,receipt=protected_mixed(oldmodel,newmodel,g,cross,x[:3],np.ones(S.labels,dtype=bool))
        self.assertLess(receipt["actual_anchor_error"],1e-9)
    def test_threshold_groups(self):
        rng=np.random.default_rng(1);score=rng.random((4,S.labels));y=score>.5
        t=threshold_groups(score,y);self.assertEqual(t.shape,(S.labels,))
        for ids in calibration_groups():self.assertEqual(len(set(t[ids])),1)
if __name__=="__main__":unittest.main()
