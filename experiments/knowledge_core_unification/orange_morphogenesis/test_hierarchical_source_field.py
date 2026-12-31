import unittest
from dataclasses import replace
import numpy as np
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField,RELW
class TestHierarchy(unittest.TestCase):
    def test_change_only_dependent_and_partial(self):
        a=RelationAtlas(tuple(f'i{i}' for i in range(32)),tuple(RELW),313,1024);s=[RelationSource.observe('i0','a'*64,[('hypernym','i1')]),RelationSource.observe('i1','b'*64,[('hypernym','i2')]),RelationSource.observe('i5','c'*64,[('hypernym','i6')]),RelationSource.observe('i6','d'*64,[('hypernym','i7')])];o=TypedRelationComposition(a,s,prepared_prefix=True);f=HierarchicalSourceField(o);p=o.pin();x=f.read('i0',expected_pin=p,width=1024,mode='specific');y=f.read('i5',expected_pin=p,width=1024,mode='specific');self.assertTrue(x.unresolved);self.assertTrue(f.verify(x,expected_pin=p));self.assertFalse(f.verify(replace(x,execution_permitted=True),expected_pin=p));self.assertFalse(x.field.flags.writeable);q=o.revoke('i1','hypernym','i2',expected_pin=p,expected_source=s[1].digest());self.assertIsNone(f.read('i0',expected_pin=p));self.assertFalse(f.verify(x,expected_pin=q));x2=f.read('i0',expected_pin=q,width=1024,mode='specific');y2=f.read('i5',expected_pin=q,width=1024,mode='specific');self.assertFalse(np.array_equal(x.field,x2.field));self.assertTrue(np.array_equal(y.field,y2.field));self.assertTrue(f.verify(y2,expected_pin=q))
