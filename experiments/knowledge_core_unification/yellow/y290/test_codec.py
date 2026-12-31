import unittest,struct
from hashlib import sha256
import numpy as np
from .codec import pack,unpack,MAGIC,MODES,_transform,_inverse
class Test(unittest.TestCase):
    def setUp(self):
        self.m=dict(owner='o',source='s',encoder='e',pins=['p'])
        self.a=np.random.default_rng(1).normal(size=(9,128)).astype('<f4');self.a[0,0]=-0.
        self.b=np.zeros((9,256),'<f4');self.w=np.array([0,2,0,1,0,0,3,0,0],dtype='u1');self.b[self.w>0]=1.
    def test_lossless(self):
        for mode in MODES:np.testing.assert_array_equal(_inverse(_transform(self.a,mode),mode,9,128).view('<u4'),self.a.view('<u4'))
        p=pack(self.a,self.b,self.w,self.m);a,b,w=unpack(p,self.m)
        np.testing.assert_array_equal(a.view('<u4'),self.a.view('<u4'));np.testing.assert_array_equal(b,self.b);np.testing.assert_array_equal(w,self.w)
        self.w[:]=0;self.b[:]=0;unpack(pack(self.a,self.b,self.w,self.m),self.m)
    def test_refusals(self):
        p=pack(self.a,self.b,self.w,self.m)
        for q,m in [(p,{**self.m,'pins':['other']}),(p[:-1],self.m)]:
            with self.assertRaises(ValueError):unpack(q,m)
        q=bytearray(p[:-32]);struct.pack_into('<I',q,len(MAGIC),65537);q=bytes(q)
        with self.assertRaises(ValueError):unpack(q+sha256(q).digest(),self.m)
        self.b[0,0]=-0.
        with self.assertRaises(ValueError):pack(self.a,self.b,self.w,self.m)
