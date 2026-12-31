import unittest
import numpy as np
from ..y276.bank import Bank
from .trie import verify,independent_root
class TestIndexedBank(unittest.TestCase):
    def test_indexed_lifecycle(self):
        a=Bank('o','e');b=Bank('o','e',commitment='patricia-v1')
        x=np.zeros((4,256),dtype='<f4');x[1]=1;w=np.array([0,128,0,0]);sm={'pins':['p']};rm={'g':.2}
        for s in ('a','b','c'):
            for z in (a,b):z.replace(s,0,sm,[(rm,x,w)],expected_root=z.root)
        self.assertEqual(a._sources,b._sources);self.assertEqual(a.counts(),b.counts())
        self.assertEqual(b.root,independent_root(a._sources,'o','e'))
        old=b.root;p=b.source_proof('a',expected_root=old)
        self.assertTrue(verify('o','e',old,'a',p,b._sources['a']))
        bad=x.copy();bad[0,0]=-0.
        with self.assertRaises(ValueError):b.replace('a',1,sm,[(rm,bad,w)],expected_root=old)
        self.assertEqual(b.root,old)
        for z in (a,b):z.revoke('a',0,expected_root=z.root)
        self.assertFalse(verify('o','e',b.root,'a',p,a._sources['a']))
        self.assertEqual(b.root,independent_root(a._sources,'o','e'))
        with self.assertRaises(ValueError):b.source_proof('a',expected_root=old)
        bb=Bank.load(b.serialize(),expected_owner='o',expected_encoder='e',expected_root=b.root)
        self.assertEqual(bb.commitment,'patricia-v1');self.assertEqual(bb.serialize(),b.serialize())
        for z in (a,b,bb):
            z.replace('a',1,sm,[(rm,x,w)],expected_root=z.root)
            np.testing.assert_array_equal(z.read('a',1,rm,expected_root=z.root,expected_meta=sm)[0],x)
        self.assertEqual(b.root,bb.root);self.assertEqual(b.root,independent_root(a._sources,'o','e'))
if __name__=='__main__':unittest.main()
