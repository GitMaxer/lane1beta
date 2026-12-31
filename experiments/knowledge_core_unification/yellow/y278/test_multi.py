import unittest,random
from ..y277.trie import put,proof,tree_root,independent_root
from .multi import update_existing,multiproof,apply
class TestMulti(unittest.TestCase):
    def test_batch_and_proof(self):
        data={str(i):{'revision':0,'value':i} for i in range(512)};node=None
        for s,v in data.items():node,_=put(node,s,v)
        changes={s:{'revision':1,'active':False} for s in random.Random(42).sample(list(data),64)}
        old={s:data[s] for s in changes};root=tree_root(node,'o','e');p=multiproof(node,changes)
        nr,np=apply('o','e',root,p,old,changes);n,allocated=update_existing(node,changes);data.update(changes)
        self.assertEqual(nr,tree_root(n,'o','e'));self.assertEqual(nr,independent_root(data,'o','e'))
        undo,_=apply('o','e',nr,np,changes,old);self.assertEqual(undo,root)
        self.assertLess(allocated,sum(len(proof(node,s)['steps'])+1 for s in changes))
        with self.assertRaises(ValueError):apply('o','e',nr,p,old,changes)
        with self.assertRaises(ValueError):update_existing(node,{'missing':1})
        with self.assertRaises(ValueError):multiproof(node,['missing'])
        with self.assertRaises(ValueError):apply('o','e',root,p,{**old,'new':1},{**changes,'new':2})
    def test_full_frontier(self):
        data={'a':1,'b':2};node=None
        for k,v in data.items():node,_=put(node,k,v)
        p=multiproof(node,data);n,_=apply('o','e',tree_root(node,'o','e'),p,data,{'a':3,'b':4})
        self.assertEqual(n,independent_root({'a':3,'b':4},'o','e'))
if __name__=='__main__':unittest.main()
