import unittest
import numpy as np
from fiber import *
from compression import *
class CompressionTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(25)
        self.C=np.zeros((1536,8));self.C[:17]=self.rng.normal(size=(17,8))
        self.cond={"witness":"a"*64,"phase":1,"owner":2551}
    def test_sparse_roundtrip(self):
        p=pack(self.C,self.cond);self.assertTrue(p["sparse"])
        got,err=validate(p,self.C,self.cond)
        self.assertEqual(p["row_count"],17);self.assertTrue(np.all(got[17:]==0))
        self.assertTrue(np.max(err)<.00001)
    def test_dense_fallback(self):
        C=self.rng.normal(size=(128,8));p=pack(C,self.cond)
        self.assertFalse(p["sparse"]);validate(p,C,self.cond)
    def test_zero_roundtrip(self):
        C=np.zeros((1536,8));p=pack(C,self.cond);got,_=validate(p,C,self.cond)
        self.assertEqual(p["row_count"],0);self.assertFalse(got.any())
    def test_condition_reject(self):
        with self.assertRaises(ValueError):unpack(pack(self.C,self.cond),{**self.cond,"phase":2})
    def test_payload_tamper(self):
        p=pack(self.C,self.cond);p["scale"][0]*=2
        with self.assertRaises(ValueError):unpack(p,self.cond)
    def test_cert_rejects_wrong_original(self):
        p=pack(self.C,self.cond);C=self.C.copy();C[0,0]+=1
        with self.assertRaises(ValueError):validate(p,C,self.cond)
    def test_100_bounded_mixtures(self):
        got,err=validate(pack(self.C,self.cond),self.C,self.cond)
        for _ in range(100):
            u=self.rng.normal(size=D);u*=BUDGET/np.sum(np.abs(u))
            target=self.rng.normal(size=len(got))
            bound=upper_relative(got,err,u,target)
            actual=rms(predict(self.C,u)-target)/rms(target)
            self.assertLessEqual(actual,bound+1e-12)
    def test_null_target_not_a_permit(self):
        got,err=validate(pack(self.C,self.cond),self.C,self.cond)
        self.assertIsNone(upper_relative(got,err,np.zeros(D),np.zeros(len(got))))
if __name__=="__main__":unittest.main()
