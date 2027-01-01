import unittest
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory,_digest
from .histories import World,SCHEMA,FEATURES,collect,request
from .law import train,predict,HistoryIndex,Tentative
from .models import BYTE_CAP,WORK_CAP
from .bench import exceptions

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w=World(272201);cls.w.initial();cls.w.extend()
        data,proof,meta=collect(cls.w.calibration);cls.data=data;cls.meta=meta
        cls.laws,cls.reports,cls.chosen,_,cls.tentative=train(cls.w.calibration,data,proof,meta,cls.w.seed)
    def prefix(self,count=2):
        samples=self.w.held[:count];o=KnowledgeBody("law-test-prefix",[i for s in samples for i in s.ids],SCHEMA)
        self.w.install(o,samples,(0,1),"test-prefix")
        m=HybridMemory.acquire(o,tuple(SCHEMA),width=256,seed=272201)
        return samples,o,m
    def test_feature_selective_admission_and_budget(self):
        self.assertEqual(self.meta["chains"],608)
        self.assertEqual(self.meta["source_receipts"],3648)
        self.assertEqual(self.meta["invalid"][35],608)
        self.assertEqual(self.chosen[8].spec.family,"tt");self.assertEqual(self.chosen[17].spec.family,"rule")
        self.assertNotIn(27,self.chosen);self.assertNotIn(35,self.chosen)
        for k,r in self.reports.items():
            self.assertLessEqual(r.get("work",0),WORK_CAP)
            if r["admitted"]:
                self.assertLessEqual(r["model_heap"],BYTE_CAP);self.assertLessEqual(r["model_wire"],BYTE_CAP)
    def test_hypothesis_source_proof_no_target_leakage(self):
        samples,o,m=self.prefix();r=request(samples[0]);law=self.chosen[8]
        result=predict(m,r,8,law,HistoryIndex.issue(o))
        self.assertEqual(result.status,"hypothesis");self.assertEqual(len(result.source_pins),4)
        self.assertTrue(all("test-prefix" in p[2]for p in result.source_pins))
        self.assertIsNone(result.level);self.assertFalse(result.execution_permitted)
        self.assertIs(law.owner,self.w.calibration)
        expected=samples[0].states[3][8]
        self.assertLess(np.max(np.abs(np.array(result.weights)-expected)),1e-6)
    def test_forged_admission_same_epoch_refused(self):
        samples,o,m=self.prefix();law=self.chosen[8];blob=law.spec.blobs[0]
        changed=replace(law.spec,blobs=(bytes([blob[0]^1])+blob[1:],*law.spec.blobs[1:]))
        forged=replace(law,spec=changed);forged=replace(forged,digest=sha256(forged.packed()).hexdigest())
        self.assertFalse(forged.current())
        r=predict(m,request(samples[0]),8,forged,HistoryIndex.issue(o))
        self.assertEqual(r.status,"stale_law");self.assertIsNone(r.weights)
    def test_tentative_cannot_infer(self):
        samples,o,m=self.prefix();r=predict(m,request(samples[0]),8,self.tentative[(8,"tt")],HistoryIndex.issue(o))
        self.assertEqual(r.status,"no_qualified_law");self.assertIsNone(r.weights)
    def test_actual_exception_acquire_correct_revoke(self):
        samples,o,m=self.prefix();r=exceptions(SimpleNamespace(prefix=o,held=samples),m,self.chosen)
        self.assertEqual(r["protected_unrelated"],1);self.assertTrue(r["law_current"])
    def test_bounded_exception_index_refuses_untracked_unknown(self):
        samples,o,m=self.prefix(3)
        for s in samples[:2]:self.w.install(o,[s],(2,),"test-target")
        m=m.refresh();h=HistoryIndex.issue(o,capacity=1)
        self.assertTrue(h.overflow)
        unknown=predict(m,request(samples[2]),8,self.chosen[8],h)
        self.assertEqual(unknown.status,"revoked_disputed_or_unknown_exception")
        fact=predict(m,request(samples[0]),8,self.chosen[8],h)
        self.assertEqual(fact.status,"observed_fact")
    def test_failed_chain_join_refused(self):
        samples,o,m=self.prefix();s=samples[0]
        for grp in ("red","blue"):
            o.write(paired(s.tag+"-event-1","test-prefix-"+grp,s.partition,s.ids[1],s.middle_pred,s.ids[2],
                           s.states[0],s.states[2],place=("lab",s.context,s.time-1),revision=1),expected_prior=0)
        m=m.refresh();result=predict(m,request(s),8,self.chosen[8],HistoryIndex.issue(o))
        self.assertEqual(result.status,"unqualified_prefix");self.assertIsNone(result.weights)
    def test_m_interference_no_source_substitution(self):
        samples,o,m=self.prefix();r=request(samples[0]);blocks=list(m.blocks)
        i=next(i for i,p in enumerate(blocks)if any(s.key==r.second for s in p.slots))
        blocks[i]=replace(blocks[i],signal=bytes(len(blocks[i].signal)))
        bad=replace(m,blocks=tuple(blocks));bad=replace(bad,generation=_digest(bad,bad.blocks))
        object.__setattr__(bad,"_validated_generation",bad.generation)
        self.assertTrue(bad.content_current())
        result=predict(bad,r,8,self.chosen[8],HistoryIndex.issue(o))
        self.assertEqual(result.status,"unrecoverable_prefix");self.assertIsNone(result.weights)
    def test_revoked_training_chain_removed_not_reconstructed(self):
        samples=[self.w.fit[0],self.w.fit[1],self.w.cal[0]]
        o=KnowledgeBody("law-small-cal",[i for s in samples for i in s.ids],SCHEMA)
        self.w.install(o,samples[:2],(0,1,2),"fit");self.w.install(o,samples[2:],(0,1,2),"cal")
        _,proof,meta=collect(o);self.assertEqual(meta["chains"],3)
        sid=samples[0].tag+"-event-2.fit-red";o.revoke(_receipt(o._active[sid][0]))
        data,newproof,newmeta=collect(o);self.assertEqual(newmeta["chains"],2);self.assertNotEqual(proof,newproof)
        self.assertEqual(len(data[8]["fit"][0]),1)
    def test_fit_cal_group_overlap_refused(self):
        samples=[self.w.fit[0],self.w.cal[0]]
        o=KnowledgeBody("law-small-shared",[i for s in samples for i in s.ids],SCHEMA)
        self.w.install(o,samples,(0,1,2),"shared")
        with self.assertRaisesRegex(ValueError,"group overlap"):collect(o)
    def test_held_truth_revision_does_not_change_prediction(self):
        samples,o,m=self.prefix();s=samples[0];req=request(s);h=HistoryIndex.issue(o)
        old=predict(m,req,8,self.chosen[8],h)
        truth=KnowledgeBody("law-small-truth",list(s.ids),SCHEMA)
        self.w.install(truth,[s],(2,),"test-truth")
        for grp in ("red","blue"):
            truth.write(paired(s.tag+"-event-2","test-truth-"+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],
                               s.states[2],s.states[0],place=("lab",s.context,s.time),revision=1),expected_prior=0)
        new=predict(m,req,8,self.chosen[8],h)
        self.assertEqual(old,new);self.assertTrue(self.chosen[8].current())

if __name__=="__main__":unittest.main()
