import unittest
from unittest.mock import patch
import numpy as np
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField,RELW
from .sharded_relation_role import ShardedRelationRole

class TestRevision(unittest.TestCase):
    def test_revision_and_replay(self):
        a=RelationAtlas(tuple(map(str,range(40))),RELW,17,1024,packed=True)
        s=RelationSource.observe('0','a'*64,[('hypernym','1')]);control=RelationSource.observe('8','c'*64,[('hypernym','9')]);o=TypedRelationComposition(a,[s,control],prepared_prefix=True,split_fallback=True,shard_fallback=True);p=o.pin()
        x=o.query('0',('hypernym',),expected_pin=p);y=o.query('8',('hypernym',),expected_pin=p);same=o._zones[('8','joint')]
        o._shards[('0','hypernym',2)]=ShardedRelationRole(a,s,'hypernym',buckets=2)
        revised=RelationSource.observe('0','b'*64,[('hypernym','2'),('mero_part','3')])
        with patch('experiments.knowledge_core_unification.orange_morphogenesis.typed_relation_composition.ShardedRelationRole',side_effect=RuntimeError('late staged fault')):
            with self.assertRaises(RuntimeError):o.replace_source(revised,expected_pin=p,expected_source=s.digest())
        self.assertEqual(o.pin(),p);self.assertEqual(o._sources['0'],s);self.assertTrue(o.verify(x,expected_pin=p));self.assertTrue(o.verify(y,expected_pin=p))
        q=o.replace_source(revised,expected_pin=p,expected_source=s.digest())
        self.assertFalse(o.verify(x,expected_pin=q));self.assertIs(o._zones[('8','joint')],same);u=o.query('8',('hypernym',),expected_pin=q);self.assertEqual(y.witnesses,u.witnesses)
        z=o.query('0',('hypernym',),expected_pin=q)
        self.assertEqual(z.paths,tuple(sorted(('0',t) for r,t in revised.edges if r=='hypernym')))
        with self.assertRaises(ValueError):o.replace_source(s,expected_pin=q,expected_source=revised.digest())
        with self.assertRaises(ValueError):o.replace_source(RelationSource.observe('0','d'*64,[('hypernym','1')]),expected_pin=p,expected_source=revised.digest())
        r=o.revoke('0','hypernym','2',expected_pin=q,expected_source=revised.digest())
        fresh=RelationSource.observe('0','e'*64,[('hypernym','2')]);u=o.replace_source(fresh,expected_pin=r,expected_source=revised.digest())
        self.assertEqual(o.query('0',('hypernym',),expected_pin=u).paths,(('0','2'),))
