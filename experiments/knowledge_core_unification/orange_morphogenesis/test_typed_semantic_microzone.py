import unittest
from dataclasses import replace
from .typed_semantic_microzone import RelationSource,RelationAtlas,RelationMicrozone
class TestTypedRelation(unittest.TestCase):
    def test_exact_source_lifecycle_and_layout(self):
        a=RelationAtlas(tuple(f'i{i}' for i in range(32)),('hypernym','antonym'),42,1024);s=RelationSource.observe('i0','a'*64,[('hypernym','i1'),('hypernym','i2'),('antonym','i3')])
        for layout in ('joint','split'):
            m=RelationMicrozone(a,s,layout=layout);p=m.pin();q=m.hypotheses('hypernym',1024,expected_pin=p);self.assertEqual(q.targets,('i1','i2'));self.assertIsNotNone(m.qualify(q,expected_pin=p))
            self.assertIsNone(m.qualify(replace(q,targets=('i1','i4')),expected_pin=p))
            with self.assertRaises(ValueError):m.revoke('hypernym','i1',expected_pin=p,expected_source='stale')
            r=m.revoke('hypernym','i1',expected_pin=p,expected_source=s.digest());self.assertIsNone(m.qualify(q,expected_pin=p))
            ref=RelationMicrozone(a,RelationSource.observe('i0','a'*64,[('hypernym','i2'),('antonym','i3')]),layout=layout)
            self.assertEqual(m.diagnostic(),ref.diagnostic());fresh=m.hypotheses('hypernym',1024,expected_pin=r);self.assertEqual(fresh.targets,('i2',));self.assertIsNotNone(m.qualify(fresh,expected_pin=r))
