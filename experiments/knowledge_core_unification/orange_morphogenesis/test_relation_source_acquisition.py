import unittest
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
class TestSourceAcquisition(unittest.TestCase):
    def test_new_source_changes_only_dependent_path(self):
        a=RelationAtlas(tuple(f'i{i}' for i in range(32)),('hypernym',),319,1024);s=[RelationSource.observe('i0','a'*64,[('hypernym','i1')]),RelationSource.observe('i5','b'*64,[('hypernym','i6')]),RelationSource.observe('i6','c'*64,[('hypernym','i7')])];o=TypedRelationComposition(a,s,prepared_prefix=True);p=o.pin();roles=('hypernym','hypernym');x=o.query('i0',roles,expected_pin=p);y=o.query('i5',roles,expected_pin=p);self.assertEqual(x.status,'unresolved');self.assertEqual(x.paths,());new=RelationSource.observe('i1','d'*64,[('hypernym','i2')]);q=o.admit_source(new,expected_pin=p);self.assertFalse(o.verify(x,expected_pin=q));z=o.query('i0',roles,expected_pin=q);self.assertEqual(z.paths,(('i0','i1','i2'),));self.assertEqual(z.status,'complete-observed-inventory');z2=o.query('i5',roles,expected_pin=q);self.assertEqual(z2.paths,y.paths);self.assertEqual(z2.witnesses,y.witnesses)
        with self.assertRaises(ValueError):o.admit_source(new,expected_pin=q)
        with self.assertRaises(ValueError):o.admit_source(RelationSource.observe('i9','e'*64,[('hypernym','i2')]),expected_pin=p)
        with self.assertRaises(ValueError):o.admit_source(RelationSource.observe('i9','e'*64,[('hypernym','absent')]),expected_pin=q)
