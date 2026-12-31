import unittest
from unittest.mock import patch
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .independent_evidence_owner import EvidencePacket,IndependentEvidenceOwner
class TestEvidence(unittest.TestCase):
    def test_duplicates_conflict_and_atomic_failure(self):
        a=RelationAtlas(('s','t','u','v'),('r:+','r:-'),374,1024)
        def packet(source,group,sign):return EvidencePacket.observe(source,group,'s','a'*64,[('r','t',sign)])
        p0=packet('a','g1',1);p1=packet('b','g2',1);o=IndependentEvidenceOwner(a,[p0,p1]);p=o.pin();x=o.query('s','r','t',expected_pin=p);self.assertEqual(x.status,'positive');self.assertIsNotNone(x.typed_witness)
        duplicate=packet('c','g1',1);q=o.add(duplicate,expected_pin=p);y=o.query('s','r','t',expected_pin=q);self.assertEqual(y.positive_groups,x.positive_groups);self.assertEqual(y.typed_witness.paths,x.typed_witness.paths);self.assertFalse(o.verify(x,expected_pin=q))
        neg=packet('d','g3',-1)
        with patch.object(TypedRelationComposition,'replace_source',side_effect=RuntimeError('late typed fault')):
            with self.assertRaises(RuntimeError):o.add(neg,expected_pin=q)
        self.assertEqual(o.pin(),q);self.assertEqual(o.query('s','r','t',expected_pin=q),y)
        r=o.add(neg,expected_pin=q);z=o.query('s','r','t',expected_pin=r);self.assertEqual(z.status,'conflict');self.assertIsNone(z.typed_witness)
        r=o.withdraw('d',expected_pin=r,expected_source=neg.digest());self.assertEqual(o.query('s','r','t',expected_pin=r).status,'positive')
        r=o.add(packet('e','g1',-1),expected_pin=r);y=o.query('s','r','t',expected_pin=r);self.assertEqual(y.status,'insufficient');self.assertEqual(y.mixed_groups,('g1',));self.assertIsNone(y.typed_witness)
        r=o.withdraw('b',expected_pin=r,expected_source=p1.digest());self.assertEqual(o.query('s','r','t',expected_pin=r).status,'insufficient')
        self.assertEqual(o.query('s','r','u',expected_pin=r).status,'insufficient')
