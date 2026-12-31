import unittest,struct
from hashlib import sha256
import numpy as np
from .codec import pack,unpack,modes,MAGIC
class Tests(unittest.TestCase):
    def test_exact_and_mixed(self):
        m=dict(owner='o',encoder='e',source='s',pins=['p'],lane='raw')
        rng=np.random.default_rng(42);a=rng.normal(size=(5,128)).astype('<f4').astype('<f8');a[0,0]=-0.
        for x in (a,a.copy()):
            x[1,0]=1e200;x[1,1]=1e-200
            p=pack(x,m);q=unpack(p,m);np.testing.assert_array_equal(q.view('<u8'),x.view('<u8'))
            p=pack(x,m,raw_only=True);np.testing.assert_array_equal(unpack(p,m).view('<u8'),x.view('<u8'))
        p=pack(a,m)
        with self.assertRaises(ValueError):unpack(p,{**m,'pins':['stale']})
        with self.assertRaises(ValueError):unpack(p[:-1],m)
        q=bytearray(p[:-32]);struct.pack_into('<I',q,len(MAGIC),65537);q=bytes(q)
        with self.assertRaises(ValueError):unpack(q+sha256(q).digest(),m)
    def test_zero_bits(self):
        m=dict(owner='o',encoder='e',source='s',pins=['p'],lane='raw')
        a=np.zeros((4,256),dtype='<f8');a[1,2]=-0.
        self.assertTrue(any(i==4 for i,_,_ in modes(a)[1]));np.testing.assert_array_equal(unpack(pack(a,m),m).view('<u8'),a.view('<u8'))
