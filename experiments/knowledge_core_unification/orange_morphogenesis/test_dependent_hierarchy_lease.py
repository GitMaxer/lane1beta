import unittest
import numpy as np
from .dependent_hierarchy_lease import DependentHierarchyLease
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField,RELW
class TestHierarchyLease(unittest.TestCase):
    def test_degree_only_invalidation(self):
        a=RelationAtlas(tuple(map(str,range(40))),RELW,349,1024,packed=True,packed_popcount=True);s=[RelationSource.observe('0','a'*64,[('hypernym','1')]),RelationSource.observe('1','b'*64,[('hypernym','2')]),RelationSource.observe('8','c'*64,[('hypernym','1')])]
        o=TypedRelationComposition(a,s,prepared_prefix=True);f=HierarchicalSourceField(o,incremental_degree=True);p=o.pin();specific=DependentHierarchyLease(f,'0',expected_pin=p,mode='specific');multi=DependentHierarchyLease(f,'0',expected_pin=p,mode='multi');self.assertNotIn('8',specific.dependencies);self.assertIn('1',specific.degree_dependencies)
        q=o.revoke('8','hypernym','1',expected_pin=p,expected_source=s[2].digest());self.assertIsNone(specific.read(expected_pin=q));x=multi.read(expected_pin=q);self.assertIsNotNone(x);self.assertTrue(f.verify(x,expected_pin=q));self.assertIsNone(multi.read(expected_pin=p))
        specific2=DependentHierarchyLease(f,'0',expected_pin=q,mode='specific');r=o.admit_source(RelationSource.observe('9','d'*64,[('hypernym','10')]),expected_pin=q);self.assertTrue(f.verify(specific2.read(expected_pin=r),expected_pin=r))
        r2=o.admit_source(RelationSource.observe('2','e'*64,[('hypernym','3')]),expected_pin=r);self.assertIsNone(specific2.read(expected_pin=r2));self.assertIsNone(multi.read(expected_pin=r2))
