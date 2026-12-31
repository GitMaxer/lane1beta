import unittest
from dataclasses import replace
from .lexical_merkle_index import LexicalMerkleIndex,record_leaf,tombstone_leaf
class TestMerkleLexical(unittest.TestCase):
    def test_exact_fresh_and_stale_mutation(self):
        vals={1:record_leaf('s','a'*64),8:record_leaf('t','b'*64)};o=LexicalMerkleIndex(19,vals.items())
        for i,v in ((1,record_leaf('s','c'*64)),(3,record_leaf('u','d'*64)),(8,tombstone_leaf('t'))):
            stage=o.stage(i,v);old=o.root
            with self.assertRaises(ValueError):o.commit(replace(stage,new_root=b'x'*32))
            self.assertEqual(o.root,old);o.commit(stage);vals[i]=v
            self.assertEqual(o.root,LexicalMerkleIndex(19,vals.items()).root)
            with self.assertRaises(ValueError):o.commit(stage)
