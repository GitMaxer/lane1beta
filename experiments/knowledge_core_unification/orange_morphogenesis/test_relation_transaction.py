import unittest
from unittest.mock import patch
from .typed_semantic_microzone import RelationAtlas,RelationSource,RelationMicrozone
from .typed_relation_composition import TypedRelationComposition
from .sharded_relation_role import ShardedRelationRole
class TestRelationTransaction(unittest.TestCase):
    def test_failure_after_zone_staging_preserves_old_receipts(self):
        a=RelationAtlas(tuple(f'i{i}' for i in range(512)),('r','q'),336,1024);s=RelationSource.observe('i0','a'*64,[('r',f'i{i}') for i in range(1,81)]+[('q','i100')]);t=RelationSource.observe('i90','b'*64,[('r','i91')]);o=TypedRelationComposition(a,[s,t],split_fallback=True,prepared_prefix=True,shard_fallback=True);p=o.pin();x=o.query('i0',('r',),expected_pin=p,frontier_limit=256);y=o.query('i90',('r',),expected_pin=p);self.assertEqual(len(x.paths),80);self.assertTrue(o._shards);old_z=dict(o._zones);old_s=dict(o._shards);old_diag={k:v.diagnostic() for k,v in old_z.items()}
        with patch.object(ShardedRelationRole,'revoke',side_effect=RuntimeError('injected later-stage failure')):
            with self.assertRaises(RuntimeError):o.revoke('i0','r','i1',expected_pin=p,expected_source=s.digest())
        self.assertEqual(o.pin(),p);self.assertEqual(o._zones,old_z);self.assertEqual(o._shards,old_s);self.assertEqual({k:v.diagnostic() for k,v in o._zones.items()},old_diag);self.assertTrue(o.verify(x,expected_pin=p,frontier_limit=256));self.assertTrue(o.verify(y,expected_pin=p));self.assertNotIn('i0',o._retired)
        q=o.revoke('i0','r','i1',expected_pin=p,expected_source=s.digest());z=o.query('i0',('r',),expected_pin=q,frontier_limit=256);self.assertEqual(len(z.paths),79);self.assertNotIn(('i0','i1'),z.paths);self.assertFalse(o.verify(x,expected_pin=q));u=o.query('i90',('r',),expected_pin=q);self.assertEqual(u.witnesses,y.witnesses)
        # Second withdrawal validates the reconstruction of previous history.
        q2=o.revoke('i0','r','i2',expected_pin=q,expected_source=s.digest());self.assertEqual(len(o.query('i0',('r',),expected_pin=q2,frontier_limit=256).paths),78)
