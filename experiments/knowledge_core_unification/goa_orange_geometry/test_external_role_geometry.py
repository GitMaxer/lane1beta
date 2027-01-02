import unittest
import numpy as np
from .external_role_geometry import (acceleration_descriptor,windows,RoleAffine,fit_affine,Cohort)
from .benchmark_external_role_geometry import choose_affine,eligible_groups


class ExternalRoleGeometryTest(unittest.TestCase):
    def test_invariant_acceleration_and_physical_duration(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(100,3));x[:,2]+=9.8
        q,_=np.linalg.qr(rng.normal(size=(3,3)))
        np.testing.assert_allclose(acceleration_descriptor(x),acceleration_descriptor(x@q),rtol=1e-12,atol=1e-12)
        for fs in (50,100):
            n=10*fs;a=np.tile(np.array([1.,2.,9.]),(n,3,1));label=np.ones(n);t=np.arange(n)/fs
            r=windows(a,label,fs,{1:1},t)
            self.assertEqual(len(r),4)
            self.assertEqual([v[1]for v in r],[0,2,4,8])
            np.testing.assert_allclose(r[0][2],np.stack([acceleration_descriptor(a[:fs,j])for j in range(3)]))
        # Timestamp gap invalidates continuity, and no fabricated interpolation.
        n=8*100;a=np.ones((n,3,3));t=np.arange(n)/100;t[401:]+=.5
        self.assertEqual(windows(a,np.ones(n),100,{1:1},t),[])

    def test_fused_source_prior_exact_in_target_coordinates(self):
        rng=np.random.default_rng(42)
        m=RoleAffine(rng.random(12),rng.random(12)+.5,rng.random(6),rng.random(6)+.5,rng.normal(size=(12,6)),rng.normal(size=6))
        mx=rng.random(12);sx=rng.random(12)+.5;my=rng.random(6);sy=rng.random(6)+.5
        W,b=m.prior_in(mx,sx,my,sy);f=RoleAffine(mx,sx,my,sy,W,b)
        x=rng.random((80,12))
        np.testing.assert_allclose(m.predict(x),f.predict(x),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(m.swap_observed().predict(x),m.predict(np.c_[x[:,6:],x[:,:6]]),rtol=1e-12,atol=1e-12)
        self.assertEqual(m.nbytes,912)
        with self.assertRaises(ValueError):m.predict(np.ones((1,18)))

    def test_group_balanced_prior_and_loao(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(120,12));g=np.repeat(np.arange(8),15);y=x@rng.normal(size=(12,6))+.1*rng.normal(size=(120,6))
        source=fit_affine(x,y,g,.01)
        a=fit_affine(x,y,g,.1,source);b=fit_affine(np.r_[x,x[:15]],np.r_[y,y[:15]],np.r_[g,g[:15]],.1,source)
        np.testing.assert_allclose(a.predict(x),b.predict(x),rtol=1e-11,atol=1e-11)
        m,row=choose_affine(x,y,g,source);self.assertEqual(row['numeric_bytes'],912);self.assertEqual(len(row['choices']),4)

    def test_role_view_omits_target_current(self):
        rng=np.random.default_rng(3);c=rng.random((8,3,6));f=rng.random((8,3,6))
        d=Cohort(np.ones(8),np.arange(1,9),np.arange(8),c,f)
        for j in (0,1,2):
            x,y,roles=d.role_views(j);poison=c.copy();poison[:,j,:]=np.nan
            self.assertEqual(x.shape,(8,12));np.testing.assert_array_equal(x,poison[:,roles,:].reshape(-1,12))
            np.testing.assert_array_equal(y,f[:,j,:])
        groups,inv=eligible_groups(d);self.assertEqual(groups.tolist(),[1])
