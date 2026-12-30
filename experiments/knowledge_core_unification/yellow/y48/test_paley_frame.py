import unittest,numpy as np
from paley_frame import signs,extend
class Test(unittest.TestCase):
    def test_exact(self):
        H=signs().astype(np.int64);np.testing.assert_equal(H@H.T,np.eye(24,dtype=int)*24)
        F=np.zeros((24,64),np.float32);F[:,:24]=np.eye(24,dtype=np.float32);d,X=extend(F,"a"*64)
        self.assertEqual(X[:24].tobytes(),F.tobytes())
        G=X.astype(np.float64)@X.astype(np.float64).T
        np.testing.assert_allclose(np.abs(G[:24,24:]),1/np.sqrt(24.),atol=1e-7)
        np.testing.assert_allclose(G[24:,24:],np.eye(24),atol=1e-7)
        self.assertEqual(extend(F,"a"*64,d)[1].tobytes(),X.tobytes())
    def test_source_migration(self):
        F=np.zeros((24,64),np.float32);F[:,:24]=np.eye(24,dtype=np.float32);d,_=extend(F,"a"*64)
        with self.assertRaises(ValueError):extend(F,"b"*64,d)
        F[0,0]=-1.
        with self.assertRaises(ValueError):extend(F,"a"*64,d)
    def test_wrong_role(self):
        F=np.zeros((24,64),np.float32);F[:,24:48]=np.eye(24,dtype=np.float32)
        with self.assertRaises(ValueError):extend(F,"a"*64)
if __name__=="__main__":unittest.main()
