import unittest,random
from .trie import put,proof,verify,tree_root,independent_root,update_root
class TestTrie(unittest.TestCase):
    def test_permutation_and_updates(self):
        names=[f's:{i}' for i in range(257)];data={s:{'revision':0,'receipt':s} for s in names}
        a=None
        for s in names:a,_=put(a,s,data[s])
        b=None;random.Random(42).shuffle(names)
        for s in names:b,_=put(b,s,data[s])
        old=tree_root(a,'o','e');self.assertEqual(tree_root(b,'o','e'),old)
        self.assertEqual(independent_root(data,'o','e'),old)
        s=names[0];p=proof(a,s);self.assertTrue(verify('o','e',old,s,p,data[s]))
        data[s]={'revision':1,'active':False};b,n=put(a,s,data[s]);new=tree_root(b,'o','e')
        self.assertEqual(new,independent_root(data,'o','e'));self.assertLess(n,40)
        nr,np=update_root('o','e',old,s,p,{'revision':0,'receipt':s},data[s]);self.assertEqual(nr,new);self.assertTrue(verify('o','e',new,s,np,data[s]))
        with self.assertRaises(ValueError):update_root('o','e',new,s,p,{'revision':0,'receipt':s},data[s])
        self.assertFalse(verify('o','e',new,s,p,{'revision':0,'receipt':s}))
        self.assertTrue(verify('o','e',new,s,proof(b,s),data[s]))
        self.assertTrue(verify('o','e',old,s,p,{'revision':0,'receipt':s}))
        self.assertTrue(verify('o','e',new,'absent',proof(b,'absent'),absent=True))
        self.assertFalse(verify('o','e',new,s,proof(b,s),absent=True))
    def test_corruption_and_scope(self):
        x=None
        for i in range(6):x,_=put(x,str(i),i)
        root=tree_root(x,'o','e');p=proof(x,'1')
        self.assertFalse(verify('different','e',root,'1',p,1))
        self.assertFalse(verify('o','e',root,'1',p,2))
        p['steps'][0][1]='00'*32
        self.assertFalse(verify('o','e',root,'1',p,1))
        self.assertTrue(verify('o','e',tree_root(None,'o','e'),'x',proof(None,'x'),absent=True))
if __name__=='__main__':unittest.main()
