import unittest
import numpy as np
from .bank import Bank,MAGIC2
from hashlib import sha256
import struct
class TestBank(unittest.TestCase):
    def setUp(self):
        self.b=Bank('owner','enc');self.x=np.zeros((3,256),dtype='<f4');self.x[1]=1;self.w=np.array([0,128,0]);self.meta={'pins':['p']};self.r={'g':.2}
    def add(self,s,rev=0,x=None):
        return self.b.replace(s,rev,self.meta,[(self.r,self.x if x is None else x,self.w)],expected_root=self.b.root)
    def test_share_and_revoke(self):
        self.add('a');old=self.add('b')
        self.assertEqual(self.b.counts()['blocks'],1);self.assertEqual(self.b.counts()['references'],2)
        new=self.b.revoke('a',0,expected_root=old)
        self.assertEqual(self.b.counts()['blocks'],1)
        with self.assertRaises(ValueError):self.b.read('a',0,self.r,expected_root=new,expected_meta=self.meta)
        with self.assertRaises(ValueError):self.b.read('b',0,self.r,expected_root=old,expected_meta=self.meta)
        np.testing.assert_array_equal(self.b.read('b',0,self.r,expected_root=new,expected_meta=self.meta)[0],self.x)
        self.b.revoke('b',0,expected_root=new);self.assertEqual(self.b.counts()['blocks'],0)
        with self.assertRaises(ValueError):self.add('a')
        self.add('a',1)
        self.assertEqual(self.b.counts()['blocks'],1)
    def test_atomic_failed_replace(self):
        old=self.add('a');bad=self.x.copy();bad[0,0]=-0.;novel=self.x.copy();novel[1]=7
        with self.assertRaises(ValueError):self.b.replace('a',1,self.meta,[(self.r,novel,self.w),({'g':.3},bad,self.w)],expected_root=old)
        self.assertEqual(self.b.root,old);self.assertEqual(self.b.counts()['references'],1);self.assertEqual(self.b.counts()['blocks'],1)
        np.testing.assert_array_equal(self.b.read('a',0,self.r,expected_root=old,expected_meta=self.meta)[0],self.x)
    def test_serialized_snapshot(self):
        old=self.add('a');blob=self.b.serialize();b=Bank.load(blob,expected_owner='owner',expected_encoder='enc',expected_root=old)
        self.assertEqual(b.serialize(),blob)
        self.assertEqual(Bank.load(b.serialize(1),expected_owner='owner',expected_encoder='enc',expected_root=old).serialize(),blob)
        # Even with outer digest refreshed, altered block changes external root.
        body=bytearray(blob[:-32]);m,n=struct.unpack_from('<II',body,len(MAGIC2));i=len(MAGIC2)+8+m;body[i]^=1
        forged=bytes(body)+sha256(body).digest()
        with self.assertRaises(ValueError):Bank.load(forged,expected_owner='owner',expected_encoder='enc',expected_root=old)
        np.testing.assert_array_equal(b.read('a',0,self.r,expected_root=old,expected_meta=self.meta)[0],self.x)
        with self.assertRaises(ValueError):Bank.load(blob,expected_owner='owner',expected_encoder='enc',expected_root='stale')
        with self.assertRaises(ValueError):Bank.load(blob[:-1]+bytes([blob[-1]^1]),expected_owner='owner',expected_encoder='enc',expected_root=old)
if __name__=='__main__':unittest.main()
