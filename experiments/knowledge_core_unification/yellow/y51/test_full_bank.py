import unittest,numpy as np
from pole_sdr_codec import Row,encode
from full_bank import pack,unpack,bank_digest,native_sdr
class Test(unittest.TestCase):
    def make(self,U):
        a=np.zeros(64,np.float32);a[0]=1;s=native_sdr([1,2,3]);r=Row(("scope","giver","person","Mia"),a,a,a,s,())
        numeric,_=encode([r]);A=np.array([.95],np.float32);P=a[None];S=s[None];digest=bank_digest(P,S,A,U)
        return pack(numeric,A,U,digest),digest
    def test_usage_sparse(self):
        U=np.ones(2048,np.float32);U[1]=1.25;U[2]=3.5
        (blob,m),h=self.make(U);r,a,u,d=unpack(blob);self.assertEqual(d,h);self.assertTrue(m["usage_sparse"]);self.assertEqual(u.tobytes(),U.tobytes());self.assertEqual(a.tobytes(),np.array([.95],np.float32).tobytes())
    def test_usage_fallback(self):
        U=np.full(2048,.73,np.float32);(blob,m),h=self.make(U);self.assertFalse(m["usage_sparse"]);self.assertEqual(unpack(blob)[2].tobytes(),U.tobytes())
    def test_corruption(self):
        U=np.ones(2048,np.float32);U[10]=2.;(blob,_),_=self.make(U);v=bytearray(blob);v[-1]^=1
        with self.assertRaises(ValueError):unpack(bytes(v))
        with self.assertRaises(ValueError):unpack(blob[:-1])
    def test_sdr_exact_known(self):
        x=native_sdr([13]);idx=np.flatnonzero(x);assert len(idx)==3
        self.assertEqual(set(idx),{(13*2654435761)%2048,(13*1597334677+31)%2048,(13*381271489+97)%2048})
if __name__=="__main__":unittest.main()
