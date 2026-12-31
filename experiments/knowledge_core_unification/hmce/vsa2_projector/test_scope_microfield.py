"""Contracts not claims of open-world semantics."""
import unittest
from dataclasses import replace
from hashlib import sha256
import json
import numpy as np
from .scope_microfield import feature,ScopeExample,ScopeCandidate,fit_router
from .scope_contrast import ContrastPair,fit_contrast
from .scope_frame import fit_frames
from .scope_knowledge import ScopeKnowledge,ScopeCheck

def point(i):return tuple(np.eye(64)[i].tolist())
def pin(s):return sha256(s.encode()).hexdigest()
def pairs(scope,anchor,other,mark,noun,stem):
    return tuple(ContrastPair(f"{stem}-{i}",scope,pin(f"p-{stem}-{i}"),pin(f"n-{stem}-{i}"),
                              (point(anchor),point(noun),point(mark)),
                              (point(other),point(noun),point(mark))) for i in range(2))
def check(tag,scope,seq):return ScopeCheck(tag,pin(tag),scope,tuple(point(i) for i in seq))

class ScopeTests(unittest.TestCase):
    def test_microfield_orthogonal_control_and_authority(self):
        v=np.eye(64)[[1,2,3,4,5]];spans=((0,1),(4,5))
        a=feature(v,spans,"binding");b=feature(v,spans,"recode")
        self.assertAlmostEqual(float(np.linalg.norm(a)),1.)
        self.assertAlmostEqual(float(a@a),float(b@b))
        with self.assertRaises(ValueError):feature(v.astype(complex),spans)
        with self.assertRaises(ValueError):ScopeCandidate("candidate","scope",0.,1.,"observed",True)
        rows=[ScopeExample(f"g-{i}",pin(str(i)),scope,point(j)) for i,(scope,j) in
              enumerate((("a",1),("b",2),(None,3),("a",1),("b",2),(None,3)))]
        m=fit_router(rows[:3],rows[3:],mode="bag")
        self.assertEqual(m.read(point(1)).context,"a")
        self.assertIsNone(m.read(point(3)).context)
        self.assertNotEqual(m.digest(),replace(m,mode="binding").digest())
        with self.assertRaises(ValueError):replace(m,prototypes=list(m.prototypes))
        with self.assertRaises(ValueError):replace(m,radius=None)
        with self.assertRaises(ValueError):fit_router(rows[:3],(rows[0],)+tuple(rows[4:]))
    def test_paired_lexical_and_ordered_frame(self):
        p=pairs("a",1,2,5,10,"a1")+pairs("a",3,4,5,11,"a2")
        c=fit_contrast(p);f=fit_frames(p)
        good=tuple(point(i) for i in (1,12,5))
        bad=tuple(point(i) for i in (1,12,6))
        self.assertEqual(c.read(bad).context,"a")
        self.assertEqual(f.read(good).context,"a")
        self.assertIsNone(f.read(bad).context)
        self.assertIsNone(f.read(tuple(point(i) for i in (9,12,5))).context)
        self.assertFalse(f.read(good).execution_permitted)
    def test_immutable_scope_knowledge_and_rehashed_receipt(self):
        p=pairs("a",1,2,5,10,"a1")+pairs("a",3,4,5,11,"a2")
        q=pairs("b",6,7,8,10,"b1")+pairs("b",13,14,8,11,"b2")
        a_checks=(check("a-good","a",(1,10,5)),check("a-unknown",None,(2,10,5)))
        b_checks=(check("b-good","b",(6,11,8)),check("b-unknown",None,(7,10,8)))
        zero=ScopeKnowledge();a,_=zero.extend(p,a_checks,expected_digest=zero.digest())
        old=a.read(a_checks[0].span);before=a.snapshot()
        self.assertIsNone(a.read(b_checks[0].span).context)
        ab,_=a.extend(q,b_checks,expected_digest=a.digest())
        self.assertEqual(ab.read(b_checks[0].span).context,"b")
        self.assertEqual(ab.read(a_checks[0].span),old);self.assertEqual(a.snapshot(),before)
        self.assertEqual(ab.snapshot(),ScopeKnowledge.restore(ab.snapshot(),expected_digest=ab.digest()).snapshot())
        with self.assertRaises(ValueError):a.extend(q,b_checks,expected_digest=zero.digest())
        with self.assertRaises(ValueError):ab.extend(p,a_checks,expected_digest=ab.digest())
        doc=json.loads(ab.snapshot());doc["payload"]["checks"][0][1]=False
        doc["sha256"]=sha256(json.dumps(doc["payload"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
        with self.assertRaises(ValueError):ScopeKnowledge.restore(json.dumps(doc,sort_keys=True,separators=(",",":")))
