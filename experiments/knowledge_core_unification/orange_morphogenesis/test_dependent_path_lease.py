import unittest
from .dependent_path_lease import DependentPathLease
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
class TestDependentLease(unittest.TestCase):
    def test_unrelated_current_and_empty_dependency(self):
        a=RelationAtlas(tuple(map(str,range(40))),('r','s'),347,1024,packed=True,packed_popcount=True)
        s=[RelationSource.observe('0','a'*64,[('r','1'),('r','2')]),RelationSource.observe('1','b'*64,[]),RelationSource.observe('8','c'*64,[('r','9')])]
        o=TypedRelationComposition(a,s,prepared_prefix=True);p=o.pin();L=DependentPathLease(o,'0',('r','r'),expected_pin=p);self.assertEqual(L.dependencies,('0','1','2'));old=L.read(expected_pin=p)
        q=o.revoke('8','r','9',expected_pin=p,expected_source=s[2].digest());self.assertIsNone(L.read(expected_pin=p));self.assertFalse(o.verify(old,expected_pin=q));self.assertEqual(L.read(expected_pin=q),o.query('0',('r','r'),expected_pin=q))
        q2=o.replace_source(RelationSource.observe('1','d'*64,[('r','5')]),expected_pin=q,expected_source=s[1].digest());self.assertIsNone(L.read(expected_pin=q2))
        L2=DependentPathLease(o,'0',('r','r'),expected_pin=q2);q3=o.admit_source(RelationSource.observe('2','e'*64,[('r','6')]),expected_pin=q2);self.assertIsNone(L2.read(expected_pin=q3))
    def test_frontier_limit_and_policy(self):
        a=RelationAtlas(tuple(map(str,range(40))),('r',),348,1024);s=[RelationSource.observe('0','a'*64,[('r','1'),('r','2')]),RelationSource.observe('1','b'*64,[('r','3'),('r','4')])]
        o=TypedRelationComposition(a,s,prepared_prefix=True);p=o.pin();L=DependentPathLease(o,'0',('r','r'),expected_pin=p,frontier_limit=1);self.assertEqual(L.dependencies,('0',));self.assertEqual(L.read(expected_pin=p),o.query('0',('r','r'),expected_pin=p,frontier_limit=1));o.prepared_prefix=False;self.assertIsNone(L.read(expected_pin=p))
