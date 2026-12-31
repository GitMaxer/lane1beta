import unittest
from unittest.mock import patch
from collections import Counter
import numpy as np
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField,RELW
from .sharded_relation_role import ShardedRelationRole
class TestIncrementalDegree(unittest.TestCase):
    def test_degree_and_fault_atomicity(self):
        a=RelationAtlas(tuple(map(str,range(40))),RELW,348,1024,packed=True,packed_popcount=True);s=[RelationSource.observe('0','a'*64,[('hypernym','1'),('hypernym','2')]),RelationSource.observe('4','b'*64,[('hypernym','1')])]
        o=TypedRelationComposition(a,s,prepared_prefix=True,split_fallback=True,shard_fallback=True);p=o.pin();f=HierarchicalSourceField(o,incremental_degree=True);g=HierarchicalSourceField(o);x=f.read('0',expected_pin=p,mode='specific');self.assertEqual(o._current_hypernym_degree(),Counter({'1':2,'2':1}));self.assertTrue(g.verify(x,expected_pin=p))
        o._shards[('0','hypernym',2)]=ShardedRelationRole(a,s[0],'hypernym',buckets=2)
        with patch.object(ShardedRelationRole,'revoke',side_effect=RuntimeError('late fault')):
            with self.assertRaises(RuntimeError):o.revoke('0','hypernym','1',expected_pin=p,expected_source=s[0].digest())
        self.assertEqual(o.pin(),p);self.assertEqual(o._current_hypernym_degree(),Counter({'1':2,'2':1}))
        q=o.revoke('0','hypernym','1',expected_pin=p,expected_source=s[0].digest());self.assertEqual(o._current_hypernym_degree(),Counter({'1':1,'2':1}))
        q=o.admit_source(RelationSource.observe('8','c'*64,[('hypernym','2')]),expected_pin=q);self.assertEqual(o._current_hypernym_degree(),Counter({'1':1,'2':2}))
        fresh=RelationSource.observe('0','d'*64,[('hypernym','1'),('hypernym','3')]);q=o.replace_source(fresh,expected_pin=q,expected_source=s[0].digest());self.assertEqual(o._current_hypernym_degree(),Counter({'1':2,'2':1,'3':1}));self.assertTrue(g.verify(f.read('0',expected_pin=q,mode='specific'),expected_pin=q))
