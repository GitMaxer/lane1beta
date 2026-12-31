import unittest
import numpy as np
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField,RELW
from .descendant_specificity import DescendantSpecificityField
class TestSpecificity(unittest.TestCase):
    def test_depth_one_and_stale(self):
        a=RelationAtlas(tuple(map(str,range(40))),RELW,365,1024,packed=True,packed_popcount=True);s=[RelationSource.observe('0','a'*64,[('hypernym','1')]),RelationSource.observe('1','b'*64,[('hypernym','2')]),RelationSource.observe('3','c'*64,[('hypernym','0')]),RelationSource.observe('4','d'*64,[('hypernym','3')])]
        o=TypedRelationComposition(a,s,prepared_prefix=True);f=HierarchicalSourceField(o);p=o.pin();x=f.read('0',expected_pin=p,width=1024,mode='specific');d=DescendantSpecificityField(f,expected_pin=p);y=d.read(x,expected_pin=p,depth=1);self.assertEqual(y.field_pin,x.field_pin);self.assertTrue(np.array_equal(y.field,x.field));z=d.read(x,expected_pin=p,depth=3);self.assertTrue(d.verify(z,expected_pin=p));self.assertFalse(np.array_equal(y.field,z.field))
        q=o.revoke('4','hypernym','3',expected_pin=p,expected_source=s[3].digest());self.assertIsNone(d.read(x,expected_pin=q,depth=3));self.assertFalse(d.verify(z,expected_pin=q))
