"""Immutable explicit-context orientation bank contracts."""
import json
import copy
import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation_interface import (
    ClauseEvidence,span_view,fit_pair)
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_bank import (
    ContextReceipt,OrientationBank)

def h(x):return sha256(x.encode()).hexdigest()

class BankContracts(unittest.TestCase):
    def setUp(self):
        basis=np.eye(64);self.a=basis[[0,10,1]];self.b=basis[[0,11,1]];self.spans=((0,1),(2,3))
    def fixture(self,prefix,flip=False):
        va=np.array(span_view(self.a,self.spans));vb=np.array(span_view(self.b,self.spans))
        sigs=((False,True,False,False,True,False),(False,False,True,True,False,False))
        fit=[]
        for g in range(8):
            for j,sig in enumerate(sigs):
                for i,x in enumerate((va,vb)):
                    for k,y in enumerate((va,vb)):
                        fit.append((f"{prefix}fit{g}",j^int(i!=k),{"last":(sig,x,y)},h(f"{prefix}fit{g}:{j}:{i}:{k}")))
        pair=fit_pair(fit);anchors=[];cal=[]
        for i in range(8):
            tok=self.a if i%2==0 else self.b
            label=i%2^int(flip)
            anchors.append(ClauseEvidence.from_tokens(f"{prefix}a{i}",h(f"{prefix}a{i}"),tok,self.spans,label))
            cal.append(ClauseEvidence.from_tokens(f"{prefix}c{i}",h(f"{prefix}c{i}"),tok,self.spans,label))
            cal.append(ClauseEvidence(f"{prefix}u{i}",h(f"{prefix}u{i}"),None,None))
        return pair,anchors,cal
    def add(self,bank,context,prefix,flip=False):
        return bank.with_context(context,*self.fixture(prefix,flip),expected_digest=bank.digest())
    def cue(self,scope,origin="observed"):
        return ContextReceipt.from_observation(scope,h("actual-cue"),self.a,self.spans,origin)
    def test_exact_retention_context_scope_and_roundtrip(self):
        empty=OrientationBank();a=self.add(empty,"A","A:");before=a.snapshot()
        qa=a.predict(self.cue("A"),self.a,self.spans)
        self.assertEqual(qa["agent_index"],0)
        self.assertEqual(a.predict(self.cue("B"),self.a,self.spans)["status"],"unknown")
        ab=self.add(a,"B","B:",True)
        self.assertEqual(a.snapshot(),before)
        self.assertEqual(ab.predict(self.cue("A"),self.a,self.spans),qa)
        qb=ab.predict(self.cue("B"),self.a,self.spans)
        self.assertEqual(qb["agent_index"],1)
        self.assertEqual(qb["context_authority"],"declared_source_context_only")
        restored=OrientationBank.restore(ab.snapshot())
        self.assertEqual(restored.predict(self.cue("A"),self.a,self.spans),qa)
        self.assertEqual(restored.predict(self.cue("B"),self.a,self.spans),qb)
    def test_tampering_and_unqualified_context(self):
        a=self.add(OrientationBank(),"A","A:")
        modified=self.a.copy();modified[0,0]+=.001
        self.assertEqual(a.predict(self.cue("A"),modified,self.spans)["status"],"unknown")
        self.assertEqual(a.predict(self.cue("A","inferred"),self.a,self.spans)["status"],"unknown")
        self.assertEqual(a.predict(self.cue("unregistered"),self.a,self.spans)["status"],"unknown")
        doc=json.loads(a.snapshot());doc["payload"]["entries"][0]["context"]="forged"
        with self.assertRaises(ValueError):OrientationBank.restore(json.dumps(doc))
    def test_source_reuse_stale_and_replacement_refuse(self):
        a=self.add(OrientationBank(),"A","A:");before=a.snapshot()
        with self.assertRaises(ValueError):self.add(a,"A","B:")
        with self.assertRaises(ValueError):self.add(a,"B","A:")
        with self.assertRaises(ValueError):
            a.with_context("B",*self.fixture("B:"),expected_digest=OrientationBank().digest())
        self.assertEqual(before,a.snapshot())
    @staticmethod
    def rehash(doc):
        raw=json.dumps(doc["payload"],sort_keys=True,separators=(",",":"),allow_nan=False)
        doc["sha256"]=sha256(raw.encode()).hexdigest()
        return json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False)
    def test_forged_rehash_cannot_change_calibrated_model_or_inventory(self):
        a=self.add(OrientationBank(),"A","A:");doc=json.loads(a.snapshot())
        for field,value in (("positive_slot",1-doc["payload"]["entries"][0]["model"]["positive_slot"]),
                            ("radius",100.),("margin",0.)):
            changed=copy.deepcopy(doc);changed["payload"]["entries"][0]["model"][field]=value
            with self.assertRaises(ValueError):OrientationBank.restore(self.rehash(changed))
        changed=copy.deepcopy(doc);e=changed["payload"]["entries"][0]
        e["groups"]=e["model"]["pair"]["fit_groups"];e["sources"]=e["model"]["pair"]["fit_sources"]
        with self.assertRaisesRegex(ValueError,"inventory"):OrientationBank.restore(self.rehash(changed))
        changed=copy.deepcopy(doc);e=changed["payload"]["entries"][0]
        e["anchors"][0]["agent_slot"]=1-e["anchors"][0]["agent_slot"]
        with self.assertRaises(ValueError):OrientationBank.restore(self.rehash(changed))
    def test_impossible_pair_geometry_refused_after_rehash(self):
        a=self.add(OrientationBank(),"A","A:");doc=json.loads(a.snapshot())
        for key,value in (("weight",[0.]*24),("threshold",99.),("support",[[0.]*24,[0.]*24])):
            changed=copy.deepcopy(doc);changed["payload"]["entries"][0]["model"]["pair"][key]=value
            with self.assertRaises(ValueError):OrientationBank.restore(self.rehash(changed))
        changed=copy.deepcopy(doc);changed["payload"]["version"]="vsa2.scoped-role-orientation-bank.v1"
        with self.assertRaises(ValueError):OrientationBank.restore(self.rehash(changed))
    def test_coherent_alternative_needs_independent_trusted_digest(self):
        a=self.add(OrientationBank(),"A","A:",False)
        b=self.add(OrientationBank(),"A","A:",True)
        # Both self-consistent evidence snapshots, opposite external actor
        # labels. Internal consistency cannot establish real source truth.
        self.assertEqual(OrientationBank.restore(b.snapshot()).predict(self.cue("A"),self.a,self.spans)["agent_index"],1)
        with self.assertRaisesRegex(ValueError,"trusted"):
            OrientationBank.restore(b.snapshot(),expected_digest=a.digest())
        self.assertEqual(OrientationBank.restore(a.snapshot(),expected_digest=a.digest()).snapshot(),a.snapshot())
    def test_failed_scope_calibration_cannot_enter_bank(self):
        pair,anchors,cal=self.fixture("C:")
        cal=[replace(r,view=span_view(self.a,self.spans)) if r.agent_slot is None else r for r in cal]
        bank=OrientationBank();before=bank.snapshot()
        with self.assertRaises(ValueError):bank.with_context("C",pair,anchors,cal,expected_digest=bank.digest())
        self.assertEqual(before,bank.snapshot())

if __name__=="__main__":unittest.main()
