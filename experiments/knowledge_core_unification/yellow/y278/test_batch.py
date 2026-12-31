import unittest
import numpy as np
from ..y276.bank import Bank
from ..y277.trie import independent_root
from .multi import multiproof,apply
class TestBatch(unittest.TestCase):
    def test_atomic_mixed(self):
        a=Bank('o','e',commitment='patricia-v1');b=Bank('o','e',commitment='patricia-v1')
        x=np.zeros((4,256),dtype='<f4');x[1]=1;w=np.array([0,128,0,0]);sm={'pins':['p']};rm={'g':.2};rec=[(rm,x,w)]
        ops=[('replace',s,0,sm,rec) for s in ('a','b','c')]
        a.transact(ops,expected_root=a.root)
        for op in ops:b.replace(*op[1:],expected_root=b.root)
        self.assertEqual(a.root,b.root)
        before=a.root;bad=x.copy();bad[0,0]=-0.
        with self.assertRaises(ValueError):a.transact([('revoke','a',0),('replace','c',1,sm,[(rm,bad,w)])],expected_root=before)
        self.assertEqual(a.root,before);self.assertEqual(a.counts(),b.counts())
        np.testing.assert_array_equal(a.read('a',0,rm,expected_root=before,expected_meta=sm)[0],x)
        old={s:a._sources[s] for s in ('a','b')};p=multiproof(a._tree,old)
        a.transact([('revoke','a',0),('replace','b',1,sm,rec)],expected_root=before)
        b.revoke('a',0,expected_root=b.root);b.replace('b',1,sm,rec,expected_root=b.root)
        nr,_=apply('o','e',before,p,old,{s:a._sources[s] for s in old})
        self.assertEqual(nr,a.root);self.assertEqual(a.root,b.root)
        a.transact([('replace','d',0,sm,rec),('revoke','c',0)],expected_root=a.root)
        self.assertEqual(a.root,independent_root(a._sources,'o','e'));self.assertEqual(a.counts()['blocks'],1)
        with self.assertRaises(ValueError):a.transact([('revoke','d',0),('revoke','d',0)],expected_root=a.root)
        self.assertEqual(a.counts()['sources'],2)
    def test_flat_compat(self):
        a=Bank('o','e');b=Bank('o','e');x=np.zeros((1,256),dtype='<f4');w=np.array([0]);m={'pins':['p']};r=[({'g':1},x,w)]
        ops=[('replace','a',0,m,r),('replace','b',0,m,r)]
        a.transact(ops,expected_root=a.root)
        for op in ops:b.replace(*op[1:],expected_root=b.root)
        self.assertEqual(a.serialize(),b.serialize())
if __name__=='__main__':unittest.main()
