import unittest
from dataclasses import replace
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .sharded_relation_role import ShardedRelationRole
class TestShardedRole(unittest.TestCase):
    def test_exact_aggregate_and_selective_withdrawal(self):
        a=RelationAtlas(tuple(f'i{i}' for i in range(128)),('r','q'),314,1024);s=RelationSource.observe('i0','a'*64,[('r',f'i{i}') for i in range(1,30)]+[('q','i50')]);z=ShardedRelationRole(a,s,'r',buckets=4);p=z.pin();w=(256,512,1024);x=z.read(w,expected_pin=p);self.assertEqual(set(x.targets),{f'i{i}' for i in range(1,30)});self.assertTrue(z.verify(x,w,expected_pin=p));self.assertFalse(z.verify(replace(x,targets=('i1',)),w,expected_pin=p));b=z.bucket('i1');q=z.revoke('i1',expected_pin=p,expected_source=s.digest());self.assertIsNone(z.read(w,expected_pin=p));y=z.read(w,expected_pin=q);self.assertEqual(set(y.targets),set(x.targets)-{'i1'});self.assertEqual(tuple(v for v in x.parts if v[0]!=b),tuple(v for v in y.parts if v[0]!=b));self.assertFalse(z.verify(x,w,expected_pin=q))
        with self.assertRaises(ValueError):z.revoke('i2',expected_pin=p,expected_source=s.digest())
