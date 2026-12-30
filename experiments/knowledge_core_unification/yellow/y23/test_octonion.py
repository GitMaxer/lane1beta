import unittest
import numpy as np
import octonion_extension as o
import quaternion_leaf as q
class Q8Detached(unittest.TestCase):
    def test_exact_matrix_identity(self):
        M=o.matrices();self.assertEqual(M.shape,(8,8,8))
        for i in range(8):
            np.testing.assert_array_equal(M[i].T@M[i],np.eye(8))
            for j in range(i):self.assertFalse(np.any(M[i].T@M[j]+M[j].T@M[i]))
    def test_random_actual_shape_role_support(self):
        rng=np.random.default_rng(3299)
        for i in range(100):
            x=np.zeros(64,np.float32);j=i%2;v=rng.normal(size=24).astype(np.float32);x[j*24:(j+1)*24]=v/np.linalg.norm(v)
            Z=np.stack([o.action(x,k)for k in range(8)]).astype(np.float64);G=Z@Z.T
            np.testing.assert_allclose(G,np.eye(8)*float(x.astype(np.float64)@x.astype(np.float64)),atol=2e-15,rtol=0)
            self.assertFalse(np.any(Z[:,:j*24]));self.assertFalse(np.any(Z[:,(j+1)*24:]))
            for k in range(3):self.assertEqual(o.action(x,k).tobytes(),q.event_action(x,k).tobytes())
        self.assertEqual(o.compatibility(),[True,True,True,False])
        with self.assertRaises(ValueError):o.action(x,8)
    def test_noncommuting_full_legacy_obstruction(self):
        zero=np.zeros((4,4),dtype=np.int8);old=np.stack([np.block([[m,zero],[zero,m]])for m in o.Q])
        np.testing.assert_array_equal(old[1]@old[2],old[3])
        # New axis 4 is valid with new M3, not with unchanged full legacy axes.
        self.assertFalse(np.any(o.MATRICES[4].T@o.MATRICES[3]+o.MATRICES[3].T@o.MATRICES[4]))
        self.assertTrue(np.any(o.MATRICES[4].T@old[3]+old[3].T@o.MATRICES[4]))
if __name__=="__main__":unittest.main()
