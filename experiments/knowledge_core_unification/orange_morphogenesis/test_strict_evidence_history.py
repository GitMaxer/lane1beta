import unittest
from hashlib import sha256
from unittest.mock import patch
from .typed_semantic_microzone import RelationAtlas
from .independent_evidence_owner import EvidencePacket
from .independent_evidence_journal import IndependentEvidenceJournal
from .typed_relation_composition import TypedRelationComposition
from .strict_evidence_history import StrictEvidenceHistory
def p(s,g,v=1,raw=None):
    return EvidencePacket.observe(s,g,'s',raw or sha256(s.encode()).hexdigest(),[('r','t',v)])
class TestStrictEvidenceHistory(unittest.TestCase):
    def setUp(self):
        self.atlas=RelationAtlas(('s','t','u'),('r:+','r:-'),390,1024)
        self.a=p('a','g');self.b=p('b','h');self.alias=p('alias','new',raw=self.a.raw_pin)
    def test_strict_alias_and_lifetime(self):
        j=StrictEvidenceHistory(self.atlas,[self.a]);pin=j.pin()
        self.assertEqual(j.query('s','r','t',expected_pin=pin).status,'insufficient')
        with self.assertRaises(ValueError):j.add(self.alias,expected_pin=pin)
        self.assertEqual(j.pin(),pin)
        q=j.add(self.b,expected_pin=pin);r=j.query('s','r','t',expected_pin=q);self.assertEqual(r.status,'positive');self.assertTrue(j.verify(r,expected_pin=q))
        w=j.withdraw('a',expected_pin=q,expected_source=self.a.digest())
        self.assertFalse(j.verify(r,expected_pin=w))
        blob,d,inner=j.seal(expected_pin=w);k=StrictEvidenceHistory.restore(self.atlas,blob,expected_archive=d,expected_pin=w,expected_inner=inner)
        self.assertEqual(k.query('s','r','t',expected_pin=w),j.query('s','r','t',expected_pin=w))
        for alias in (self.alias,p('same-group','g',raw=self.a.raw_pin),p('changed-sign','other',-1,raw=self.a.raw_pin)):
            with self.assertRaises(ValueError):k.add(alias,expected_pin=w)
        with self.assertRaises(ValueError):StrictEvidenceHistory.restore(self.atlas,blob,expected_archive=d,expected_pin=inner,expected_inner=inner)
        fresh=p('fresh','m');self.assertEqual(k.add(fresh,expected_pin=w),j.add(fresh,expected_pin=w))
    def test_legacy_reuse_refused_before_publish(self):
        with self.assertRaises(ValueError):StrictEvidenceHistory(self.atlas,[self.a,self.alias])
        old=IndependentEvidenceJournal(self.atlas,[self.a]);q=old.add(self.alias,expected_pin=old.owner.pin());blob,d=old.seal(expected_pin=q)
        self.assertEqual(old.owner.query('s','r','t',expected_pin=q).status,'positive')
        with self.assertRaises(ValueError):StrictEvidenceHistory.restore(self.atlas,blob,expected_archive=d,expected_pin='a'*64,expected_inner=q)
    def test_fault_and_bypass(self):
        j=StrictEvidenceHistory(self.atlas,[self.a]);q=j.pin()
        with patch.object(TypedRelationComposition,'replace_source',side_effect=RuntimeError('late fault')):
            with self.assertRaises(RuntimeError):j.add(self.b,expected_pin=q)
        self.assertEqual(j.pin(),q);r=j.add(self.b,expected_pin=q)
        inner=j._journal;inner.add(p('other','q'),expected_pin=inner.owner.pin())
        with self.assertRaises(ValueError):j.query('s','r','t',expected_pin=r)
