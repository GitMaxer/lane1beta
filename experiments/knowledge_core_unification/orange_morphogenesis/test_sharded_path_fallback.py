import unittest
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
class TestShardedPathFallback(unittest.TestCase):
    def test_role_fallback_proofs(self):
        a=RelationAtlas(tuple(f'i{i}' for i in range(512)),('r',),316,1024);s=RelationSource.observe('i0','a'*64,[('r',f'i{i}') for i in range(1,60)]);o=TypedRelationComposition(a,[s],widths=(256,512,1024),split_fallback=True,prepared_prefix=True,shard_fallback=True);p=o.pin();x=o.query('i0',('r',),expected_pin=p);self.assertEqual(len(x.paths),59);self.assertTrue(o.verify(x,expected_pin=p));self.assertEqual(x.status,'complete-observed-inventory');q=o.revoke('i0','r','i1',expected_pin=p,expected_source=s.digest());self.assertIsNone(o.query('i0',('r',),expected_pin=p));y=o.query('i0',('r',),expected_pin=q);self.assertEqual(len(y.paths),58);self.assertNotIn(('i0','i1'),y.paths);self.assertTrue(o.verify(y,expected_pin=q))

    def test_single_hop_bound_not_multihop(self):
        a=RelationAtlas(tuple(f'i{i}' for i in range(512)),('r',),317,1024);s=RelationSource.observe('i0','a'*64,[('r',f'i{i}') for i in range(1,81)]);o=TypedRelationComposition(a,[s],split_fallback=True,prepared_prefix=True,shard_fallback=True);p=o.pin();x=o.query('i0',('r',),expected_pin=p);self.assertEqual(x.status,'unresolved');y=o.query('i0',('r',),expected_pin=p,frontier_limit=256);self.assertEqual(len(y.paths),80);self.assertTrue(o.verify(y,expected_pin=p,frontier_limit=256))
        with self.assertRaises(ValueError):o.query('i0',('r','r'),expected_pin=p,frontier_limit=256)
        with self.assertRaises(ValueError):o.query('i0',('r',),expected_pin=p,frontier_limit=257)
