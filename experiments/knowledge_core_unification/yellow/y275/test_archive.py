import unittest
import numpy as np
from .archive import pack,Archive
class TestArchive(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((12,256),dtype='<f4');self.w=np.zeros(12,dtype=np.uint8);self.w[[1,4,7,10]]=128
        self.x[self.w>0]=np.random.default_rng(42).normal(size=(4,256))
        self.meta=dict(owner='a',source='b',encoder='c',clock=0)
    def test_exact_time_and_source(self):
        b=pack(self.x,self.w,self.meta);a=Archive(b,self.meta)
        np.testing.assert_array_equal(a.dense().view('<u4'),self.x.view('<u4'))
        for i in range(len(self.x)):np.testing.assert_array_equal(a.at(i),self.x[i])
        with self.assertRaises(ValueError):Archive(b,{**self.meta,'owner':'other'})
        with self.assertRaises(ValueError):Archive(b[:-1]+bytes([b[-1]^1]),self.meta)
        with self.assertRaises(IndexError):a.at(-1)
    def test_bitwise_silent_refusal(self):
        self.x[0,0]=-0.
        with self.assertRaises(ValueError):pack(self.x,self.w,self.meta)
    def test_empty_event_payload(self):
        self.x[:]=0;self.w[:]=0
        a=Archive(pack(self.x,self.w,self.meta),self.meta)
        np.testing.assert_array_equal(a.dense(),self.x)
if __name__=='__main__':unittest.main()
