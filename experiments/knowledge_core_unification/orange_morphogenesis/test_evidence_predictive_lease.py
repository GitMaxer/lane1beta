import unittest
from dataclasses import replace
from hashlib import sha256
from .typed_semantic_microzone import RelationAtlas
from .independent_evidence_owner import EvidencePacket,IndependentEvidenceOwner
from .evidence_predictive_lease import EvidencePredictiveLease

def p(s,g,v,subject='s',target='t',raw=None):
    return EvidencePacket.observe(s,g,subject,raw or sha256(s.encode()).hexdigest(),[('r',target,v)])
class TestPredictiveLease(unittest.TestCase):
    def setUp(self):
        self.atlas=RelationAtlas(('s','t','u'),('r:+','r:-'),389,1024)
        self.f=[p('f1','g1',1),p('f2','g2',1),p('f3','g3',-1)]
        self.o=IndependentEvidenceOwner(self.atlas,self.f);self.op=self.o.pin()
        self.c=[p('c'+str(i),'cal'+str(i),1)for i in range(9)]
    def lease(self,c=None,**kw):return EvidencePredictiveLease(self.o,self.c if c is None else c,expected_owner=self.op,**kw)
    def test_conflict_prediction_is_not_fact(self):
        l=self.lease();r=l.predict('s','r','t',expected_pin=l.pin());self.assertEqual(r.evidence.status,'conflict');self.assertIsNone(r.evidence.typed_witness);self.assertTrue(r.admitted);self.assertFalse(r.execution_permitted);self.assertTrue(l.verify(r,expected_pin=l.pin()));self.assertFalse(l.verify(replace(r,execution_permitted=True),expected_pin=l.pin()));self.assertEqual(l.bound,.2)
        with self.assertRaises(AttributeError):l.threshold=-1
        self.assertFalse(l.verify(replace(r,evidence=None),expected_pin=l.pin()))
        x=l.predict('s','r','u',expected_pin=l.pin());self.assertFalse(x.admitted)
        q=l.pin();l.withdraw_cal(self.c[0].source,expected_pin=q,expected_source=self.c[0].digest());self.assertFalse(l.verify(r,expected_pin=q));self.assertEqual(self.o.pin(),self.op)
    def test_rank_strict_and_group_counts(self):
        c=list(self.c);c[0]=p('c0','cal0',-1);c[1]=p('c1','cal1',-1);c.append(p('dup','cal0',-1))
        l=self.lease(c);self.assertEqual(l.groups,9);self.assertFalse(l.predict('s','r','t',expected_pin=l.pin()).admitted)
        l=self.lease(alpha=.01);self.assertEqual(l.k,0);self.assertFalse(l.predict('s','r','t',expected_pin=l.pin()).admitted)
    def test_independence_and_lifecycle(self):
        for bad in (p('new','g1',1),p('new','new',1,raw=self.f[0].raw_pin),p('new','new',1,raw=self.c[0].raw_pin)):
            with self.assertRaises(ValueError):self.lease([*self.c,bad])
        l=self.lease();self.o.add(p('f4','g4',1),expected_pin=self.op);self.assertIsNone(l.predict('s','r','t',expected_pin=l.pin()))
    def test_fit_raw_alias(self):
        o=IndependentEvidenceOwner(self.atlas,[*self.f,p('other','g4',1,raw=self.f[0].raw_pin)])
        with self.assertRaises(ValueError):EvidencePredictiveLease(o,self.c,expected_owner=o.pin())
