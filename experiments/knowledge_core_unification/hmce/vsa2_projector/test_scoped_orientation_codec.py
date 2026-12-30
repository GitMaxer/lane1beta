"""Lossless compact codec contracts; v2 bank remains authoritative."""
import copy
import json
import unittest
from experiments.knowledge_core_unification.hmce.vsa2_projector import scoped_orientation_codec as c
from experiments.knowledge_core_unification.hmce.vsa2_projector import test_scoped_orientation_bank as fixture
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_bank import OrientationBank

class CompactContracts(unittest.TestCase):
    def setUp(self):
        self.f=fixture.BankContracts();self.f.setUp()
        self.a=self.f.add(OrientationBank(),"A","A:")
        self.ab=self.f.add(self.a,"B","B:",True)
        self.pin=self.ab.digest();self.blob=c.encode(self.ab)
    def rehash(self,doc):
        doc["sha256"]=c._sha(doc["payload"])
        return c._dump(doc)
    def reject(self,fn):
        doc=json.loads(self.blob);fn(doc["payload"])
        with self.assertRaises(ValueError):c.decode(self.rehash(doc),expected_digest=self.pin)
    def test_roundtrip_exact_and_empty(self):
        for bank in (OrientationBank(),self.a,self.ab):
            restored=c.decode(c.encode(bank),expected_digest=bank.digest())
            self.assertEqual(restored.snapshot(),bank.snapshot())
            for scope in ("A","B","unknown"):
                args=(self.f.cue(scope),self.f.a,self.f.spans)
                self.assertEqual(restored.predict(*args),bank.predict(*args))
        self.assertLess(len(self.blob),len(self.ab.snapshot()))
    def test_invalid_ref_rehashed(self):
        for value in (True,-1,999999,None,"0"):
            self.reject(lambda p:p["entries"][0]["model"]["pair"]["support"].__setitem__(0,value))
    def test_malformed_pool_rehashed(self):
        self.reject(lambda p:p["view_pool"][0].pop())
        self.reject(lambda p:p["view_pool"].append(copy.deepcopy(p["view_pool"][0])))
        def extra(p):
            x=copy.deepcopy(p["view_pool"][0]);x[0]=.123456789
            p["view_pool"].append(x)
        self.reject(extra)
    def test_canonical_first_use_with_exact_expansion(self):
        def reorder(p):
            p["view_pool"][0],p["view_pool"][1]=p["view_pool"][1],p["view_pool"][0]
            remap=lambda i:1-i if i in (0,1) else i
            for e in p["entries"]:
                e["model"]["pair"]["support"]=[remap(i) for i in e["model"]["pair"]["support"]]
                for r in e["anchors"]+e["calibration"]:
                    if r["view"] is not None:r["view"]=remap(r["view"])
        self.reject(reorder)
    def test_changed_valid_reference_and_external_pin(self):
        self.reject(lambda p:p["entries"][0]["anchors"][0].__setitem__("view",1))
        with self.assertRaises(ValueError):c.decode(c.encode(self.a),expected_digest=self.pin)
        with self.assertRaises(ValueError):c.decode(self.blob,expected_digest="not-a-pin")
        with self.assertRaises(ValueError):c.decode(self.blob+"\n",expected_digest=self.pin)
    def test_bounds_and_malformed_inventory(self):
        self.reject(lambda p:p["entries"].extend([p["entries"][0]]*c.MAX_ENTRIES))
        self.reject(lambda p:p["entries"][0]["groups"].pop())
        self.reject(lambda p:p["entries"][0]["anchors"].pop())
        self.reject(lambda p:p["entries"][0]["model"]["pair"].__setitem__("support",[]))
