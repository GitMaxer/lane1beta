import unittest,json
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,FEATURES
from ..purple_hkb_deep_law_jan01.law import field as fact_field
from ..purple_hkb_fast_tape_jan01.law import train,rebind
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from ..purple_compact_sole_jan01.gate import CompactGate,CodecPolicy
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from .exchange import issue,verify

def fixture(seed,n=12):
    w=World(seed);w.install(w.calibration,w.fit[:128],(0,1,2),'fit');w.install(w.calibration,w.cal,(0,1,2),'cal')
    PersistentAtlas.attach(w.calibration);train_body=PersistentCompactGate(w.calibration,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),100000000);obs=Observer(train_body)
    _,_,chosen,_,_=train(obs.tape,seed,features=(17,))
    if 17 not in chosen:raise AssertionError('predeclared rule not admitted')
    # Independent held prefixes and held truth only after training.
    w.install(w.prefix,w.held[:n],(0,1),'held-prefix');w.install(w.truth,w.held[:n],(2,),'held-truth')
    return w,obs,chosen[17]
def carrier(w,kind):
    o=KnowledgeBody.loads(w.prefix.dumps());p=CodecPolicy(tuple(sorted(SCHEMA)),w.seed,representation='flat'if kind=='flat'else'compact',locality='direct'if kind=='flat'else'context')
    if kind=='raw':return BodyInterface(HybridMemory.acquire(o,tuple(SCHEMA),width=512,seed=w.seed),o)
    if kind=='persistent':PersistentAtlas.attach(o);return PersistentCompactGate(o,p,100000000)
    return CompactGate(o,p,100000000)
def packet(s,group,rev,after):
    return paired(s.tag+'-exception','exception-'+group,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],after,place=('lab',s.context,s.time),revision=rev)
def result(raw):return json.loads(raw)['result']

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w,cls.obs,cls.law=fixture(278301)
    def test_exact_fact_and_hypothesis_separate(self):
        for kind in ('raw','flat','compact','persistent'):
            b=carrier(self.w,kind);s=self.w.held[0];req=request(s);raw=issue(b,req,17,self.obs,self.law);r=result(raw)
            self.assertEqual(r['status'],'hypothesis');self.assertIsNone(r['level']);self.assertFalse(r['source_authority']);self.assertTrue(verify(raw,b,req,17,self.obs,self.law))
            self.assertEqual(len(json.loads(raw)['prefix_geometry_proofs']),2)
            b.write((Write(packet(s,'red',0,s.states[3]),None),));self.assertNotEqual(result(issue(b,req,17,self.obs,self.law))['status'],'hypothesis');self.assertFalse(verify(raw,b,req,17,self.obs,self.law))
            b.write((Write(packet(s,'blue',0,s.states[3]),None),));z=issue(b,req,17,self.obs,None);self.assertEqual(result(z)['status'],'observed_fact');self.assertIsNone(json.loads(z)['model']);self.assertEqual(json.loads(z)['factual']['factual']['status'],'observed')
            rv=tuple(Revoke(_receipt(p))for p,row in b.owner._active.values() if row.event==s.tag+'-exception');b.write(rv);z=result(issue(b,req,17,self.obs,self.law));self.assertEqual(z['status'],'revoked_disputed_or_unknown_exception');self.assertIsNone(z['weights'])
    def test_independent_law_and_typed_request_binding(self):
        b=carrier(self.w,'flat');req=request(self.w.held[1]);raw=issue(b,req,17,self.obs,self.law)
        self.assertEqual(raw,issue(b,replace(req,cell=(9,)*6,tag='forged fixture'),17,self.obs,self.law))
        self.assertFalse(verify(raw,b,request(self.w.held[2]),17,self.obs,self.law));self.assertFalse(verify(raw,b,req,8,self.obs,self.law))
        self.assertFalse(verify(raw,b,req,17,self.obs,replace(self.law,cal_max=0)))
        self.assertFalse(verify(raw[:-1]+b' ',b,req,17,self.obs,self.law))
        self.assertEqual(result(issue(b,req,27,self.obs,None))['status'],'no_qualified_law')
    def test_pending_memory_preserves_factual_lane_and_refuses_hypothesis(self):
        b=carrier(self.w,'persistent');req=request(self.w.held[0]);s=self.w.held[0];b.combined_budget=b.allocation()['combined'];z=b.write((Write(packet(s,'red',0,s.states[3]),None),));self.assertEqual(z.status,'source_committed_memory_pending')
        frame=json.loads(issue(b,req,17,self.obs,self.law));self.assertEqual(frame['result']['status'],'pending_memory');self.assertIsNone(frame['result']['weights']);self.assertGreater(len(frame['factual']['factual']['pins']),0)
        self.assertEqual(b.resume(budget=100000000).status,'source_and_memory_current');self.assertNotEqual(result(issue(b,req,17,self.obs,self.law))['status'],'hypothesis')
    def test_training_source_revision_and_rebind(self):
        w,o,law=fixture(278303,3);b=carrier(w,'flat');req=request(w.held[0]);raw=issue(b,req,17,o,law);self.assertEqual(result(raw)['status'],'hypothesis')
        o.write(tuple(revision(w.fit[0],1,0,.2,restore=True)));self.assertFalse(law.current());self.assertNotEqual(result(issue(b,req,17,o,law))['status'],'hypothesis')
        new=rebind(law);self.assertIs(new.spec,law.spec);self.assertEqual(result(issue(b,req,17,o,new))['status'],'hypothesis');self.assertFalse(verify(raw,b,req,17,o,new))
        o.rebuild();self.assertFalse(new.current());self.assertNotEqual(result(issue(b,req,17,o,new))['status'],'hypothesis')
    def test_wrong_type_and_unknown_role(self):
        b=carrier(self.w,'flat');req=request(self.w.held[0]);bad=replace(req,target=(*req.target[:4],'unknown-role',*req.target[5:]))
        self.assertNotEqual(result(issue(b,bad,17,self.obs,self.law))['status'],'hypothesis')
        with self.assertRaises(ValueError):issue(object(),req,17,self.obs,self.law)
