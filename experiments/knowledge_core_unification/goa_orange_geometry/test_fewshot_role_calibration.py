import unittest
import numpy as np
from .fewshot_role_calibration import (support_indices,select_support,physical_role_average_prior,fit_local,choose_local,offset_only,SCALE_FLOOR)
from .external_role_geometry import Cohort


class FewShotRoleTest(unittest.TestCase):
    def test_support_nested_balanced_metadata_only(self):
        actor=np.repeat([1,2,3],24);act=np.tile(np.repeat(np.arange(1,7),4),3);t=np.tile(np.arange(24),3)
        idx=support_indices(actor,act,t,[1,2],3,7)
        self.assertTrue(set(idx[2])<=set(idx[4])<=set(idx[8]))
        for k,r in idx.items():
            self.assertEqual(len(r),2*k);self.assertEqual(set(actor[r]),{1,2});self.assertTrue(np.all(act[r]!=3))
            self.assertEqual(len(r[actor[r]==1]),k)
        rng=np.random.default_rng(42);c=Cohort(actor,act,t,rng.random((72,3,6)),rng.random((72,3,6)))
        support,proof=select_support(c,idx[2]);self.assertEqual(proof,68);self.assertEqual(len(support.actor),4)
        np.testing.assert_array_equal(support.future,c.future[idx[2]])

    def test_small_support_floor_and_public_prior(self):
        x=np.ones((6,12));y=np.ones((6,6))*2;g=np.repeat([1,2,3],2)
        m=fit_local(x,y,g,.1)
        self.assertTrue(np.all(m.sx>=SCALE_FLOOR));self.assertTrue(np.all(m.sy>=SCALE_FLOOR))
        p=physical_role_average_prior();np.testing.assert_array_equal(p.predict(x),np.ones((6,6)))
        v=fit_local(x,y,g,.1,p,False);self.assertEqual(v.nbytes,m.nbytes);self.assertEqual(m.nbytes,912)
        self.assertTrue(np.isfinite(v.predict(x)).all())

    def test_offset_only_retains_physical_linear_part(self):
        rng=np.random.default_rng(51);x=rng.random((6,12));g=np.repeat([1,2,3],2);p=physical_role_average_prior();y=p.predict(x)+np.arange(6)/10
        m=offset_only(p,x,y,g)
        np.testing.assert_array_equal(m.W,p.W)
        np.testing.assert_allclose(m.predict(x),y,atol=1e-14)
        q=rng.random((10,12));np.testing.assert_allclose(m.predict(q)-p.predict(q),np.broadcast_to(np.arange(6)/10,(10,6)))

    def test_support_only_loao_and_actor_balance(self):
        rng=np.random.default_rng(51);x=rng.random((12,12));y=rng.random((12,6));g=np.repeat([1,2,3],4)
        m,st=choose_local(x,y,g,physical_role_average_prior(),True)
        n=fit_local(x,y,g,st['ridge'],physical_role_average_prior(),True)
        np.testing.assert_array_equal(m.predict(x),n.predict(x))
        extra=fit_local(np.r_[x,x[:4]],np.r_[y,y[:4]],np.r_[g,g[:4]],st['ridge'],physical_role_average_prior(),True)
        np.testing.assert_allclose(m.predict(x),extra.predict(x),rtol=1e-11,atol=1e-11)
