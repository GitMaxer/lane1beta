import unittest
import numpy as np
from .contact_transport import ContactProjector

class TransportTests(unittest.TestCase):
    def setUp(self):
        m = np.arange(64) % 7
        self.p = ContactProjector(np.arange(7)[:, None] == m, seed=42)
        self.x = np.random.default_rng(42).normal(size=(7,64))

    def test_isometry(self):
        for b in range(7):
            for mode in ('balanced', 'gather', 'dense'):
                p = self.p.chart(b,mode)
                np.testing.assert_allclose(p @ p.T, np.eye(len(p)), atol=1e-12)
                self.assertLessEqual(np.linalg.norm(p @ self.x[b]), np.linalg.norm(self.x[b])+1e-12)

    def test_mask_and_role_locality(self):
        a=self.p.project(self.x)
        x=self.x.copy(); x[2] *= -1
        b=self.p.project(x)
        np.testing.assert_array_equal(a.branch_values[np.arange(7)!=2], b.branch_values[np.arange(7)!=2])
        np.testing.assert_array_equal(a.branch_values[2], -b.branch_values[2])
        self.assertTrue(np.all(a.branch_values[~self.p.mask] == 0))
        np.testing.assert_array_equal(a.values,a.branch_values.sum(axis=0))
        self.assertFalse(a.values.flags.writeable)

    def test_budget_and_energy(self):
        for mode in ('balanced','gather','dense','flat'):
            for k in (0,1,7,24,64):
                f=self.p.project(self.x,mode=mode,budget=k,energy=(1.,.04,1.,1.,0.,1.,1.))
                self.assertLessEqual(f.contact_count,k)
                self.assertEqual(f.per_branch_count[1],0)
                self.assertEqual(f.per_branch_count[4],0)
                self.assertLessEqual(f.delivered_squared_norm, f.pre_budget_squared_norm*(1+1e-7) + 1e-9)
                if k>=5: self.assertTrue(all(f.per_branch_count[i] >= 1 for i in [0,2,3,5,6]))
    
    def test_equivalent_to_explicit_matrix(self):
        f=self.p.project(self.x)
        r=self.p.reconstruct(f)
        for b in range(7):
            p=self.p.chart(b)
            np.testing.assert_allclose(f.branch_values[b,self.p.indices[b]],p@self.x[b],rtol=1e-6,atol=1e-7)
            np.testing.assert_allclose(r[b],p.T@p@self.x[b],rtol=1e-6,atol=1e-7)

    def test_flat_collisions(self):
        f=self.p.project(self.x,mode='flat');g=self.p.project(self.x[[1,0,2,3,4,5,6]],mode='flat')
        np.testing.assert_allclose(f.values,g.values,atol=1e-7)
        self.assertGreater(np.linalg.norm(self.p.project(self.x).values-self.p.project(self.x[[1,0,2,3,4,5,6]]).values),.1)

    def test_refusals(self):
        for x in (np.ones((7,64)),np.zeros((7,64)),np.ones((7,63))):
            with self.assertRaises(ValueError):ContactProjector(x)
        for x in (np.ones((7,63)),np.full((7,64),np.nan),np.ones((7,64),dtype=complex),np.full((7,64),1e100)):
            with self.assertRaises(ValueError):self.p.project(x)
        with self.assertRaises(ValueError):self.p.project(self.x,budget=-1)
        with self.assertRaises(ValueError):self.p.project(self.x,energy=(1,)*6)

if __name__ == '__main__': unittest.main()
