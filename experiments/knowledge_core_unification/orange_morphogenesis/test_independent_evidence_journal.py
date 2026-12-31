import unittest
from .typed_semantic_microzone import RelationAtlas
from .independent_evidence_owner import EvidencePacket
from .independent_evidence_journal import IndependentEvidenceJournal
class TestEvidenceJournal(unittest.TestCase):
    def test_exact_history_restore_and_replay(self):
        a=RelationAtlas(('s','t','u','v'),('r:+','r:-'),377,1024);x=EvidencePacket.observe('x','g1','s','a'*64,[('r','t',1)]);y=EvidencePacket.observe('y','g2','s','b'*64,[('r','t',1)]);z=EvidencePacket.observe('z','g3','s','c'*64,[('r','t',-1)])
        j=IndependentEvidenceJournal(a,[x,y]);p=j.owner.pin();q=j.add(z,expected_pin=p);q=j.withdraw('z',expected_pin=q,expected_source=z.digest());blob,h=j.seal(expected_pin=q);k=IndependentEvidenceJournal.restore(a,blob,expected_archive=h,expected_pin=q);self.assertEqual(j.owner.query('s','r','t',expected_pin=q),k.owner.query('s','r','t',expected_pin=q))
        with self.assertRaises(ValueError):k.add(z,expected_pin=q)
        with self.assertRaises(ValueError):IndependentEvidenceJournal.restore(a,blob,expected_archive=h,expected_pin=p)
        with self.assertRaises(ValueError):IndependentEvidenceJournal.restore(a,blob+b'x',expected_archive=h,expected_pin=q)
