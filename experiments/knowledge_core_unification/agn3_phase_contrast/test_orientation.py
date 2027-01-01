import unittest
import numpy as np
from contact_orientation import orient,OrientedChart,ANGLE
from blue_contact_native.upstream.contact_transport import ContactProjector

class OrientationTests(unittest.TestCase):
 def test_angle_norm_sign_and_support(self):
    for seed in range(32):
        r=np.random.default_rng(seed);x=r.normal(size=(7,64)).astype(np.float32);x[r.random(x.shape)<.8]=0;w=r.normal(size=x.shape);a,aa=orient(x,w,np.random.default_rng(seed+100));s,sa=orient(x,w,np.random.default_rng(seed+100),sham=True)
        self.assertEqual(aa,sa);np.testing.assert_array_equal(a!=0,x!=0);np.testing.assert_array_equal(s!=0,x!=0)
        np.testing.assert_allclose(np.linalg.norm(a.astype(float),axis=1),np.linalg.norm(x.astype(float),axis=1),rtol=1e-7,atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(s.astype(float),axis=1),np.linalg.norm(x.astype(float),axis=1),rtol=1e-7,atol=1e-9)
        old=(x*w).sum(1);al=(a*w).sum(1);sh=(s*w).sum(1)
        np.testing.assert_array_equal(np.sign(old),np.sign(al));np.testing.assert_array_equal(np.sign(old),np.sign(sh));self.assertTrue(np.all(abs(al)+1e-6>=abs(old)))
        for b,t in aa:
            self.assertLessEqual(t,ANGLE);norm=np.linalg.norm(x[b].astype(float));u=x[b]/norm
            self.assertAlmostEqual(float(np.dot(a[b]/norm,u)),float(np.cos(t)),places=6)
            self.assertAlmostEqual(float(np.dot(s[b]/norm,u)),float(np.cos(t)),places=6)
            self.assertAlmostEqual(float(sh[b]),float(old[b]*np.cos(t)),places=5)
 def test_underqualified_abstains(self):
    x=np.zeros((7,64),np.float32);x[:,:2]=1;w=np.ones_like(x)
    a,used=orient(x,w,np.random.default_rng(1));self.assertEqual(used,());np.testing.assert_array_equal(a,x)
 def test_off_and_invalid(self):
    x=np.ones((7,64),np.float32);w=np.arange(448).reshape(7,64);a,_=orient(x,w,np.random.default_rng(1),angle=0);np.testing.assert_array_equal(a,x)
    for bad in (-1,10,float('nan')):
        with self.assertRaises(ValueError):orient(x,w,np.random.default_rng(1),angle=bad)
 def test_actual_chart_flat_unchanged(self):
    r=np.random.default_rng(3);mask=np.arange(7)[:,None]==np.arange(64)[None,:]%7;x=r.normal(size=(7,64));base=ContactProjector(mask,seed=5);w=r.normal(size=(7,64));chart=OrientedChart(base,w,2)
    orig=base.project(x,mode='flat',budget=32);same=chart.project(x,mode='flat',budget=32);np.testing.assert_array_equal(orig.branch_values,same.branch_values)
    orig=base.project(x,mode='balanced',budget=32);a=chart.project(x,mode='balanced',budget=32);np.testing.assert_array_equal(orig.branch_values!=0,a.branch_values!=0);self.assertEqual(orig.per_branch_count,a.per_branch_count)
if __name__=='__main__':unittest.main()
