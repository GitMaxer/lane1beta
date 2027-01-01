import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from .hkb_query_lease import HKBQueryLease
from .hkb_bridge import BoundOperatorReader
from .query_session import PreparedModelHandle,StaleSession
from .engine import OperatorBank,Program,Bind,ZonePage,KnowledgeFrame
from .prepared import PreparedResonator
from .tensor_sketch import TensorSketch
from .hkb_adaptive_path import EventRef,query,capture_pair,pack_field,observation_packet,verify_body_blob
from .benchmark_hkb_adaptive_path import random_field,build_body
from ..hkb.lattice import Field
from .work_budget import WorkBudget


def typed_fixture(seed=13901,counts=(2,2,4)):
    verify_body_blob();rng=np.random.default_rng(seed);records=[]
    nfit,ncal,nheld=counts
    for i in range(sum(counts)):
        key=f'lease-{seed}-{i}'
        r=EventRef('north','calibration',1,'give',key,key+'-left',key+'-right','fit'if i<nfit else'validate')
        records.append((r,random_field(rng,False),random_field(rng,False)))
    b=build_body('typed-lease-'+str(seed),records,('give',));pairs=[capture_pair(b,r)for r,_,_ in records]
    fit=tuple(p.forward for p in pairs[:nfit]);cal=tuple(p.forward for p in pairs[nfit:nfit+ncal]);held=pairs[nfit+ncal:]
    fields=[KnowledgeFrame(pack_field(p.before))for p in held]
    bank=OperatorBank({}, {'a':TensorSketch.create(24,24,64,seed+1),'b':TensorSketch.create(24,16,64,seed+2)})
    def pg(i,l,r,op):return ZonePage(Program('p'+str(i),(Bind(l,r,'out',op,'dense'),),'out'),rng.normal(size=(64,3)),normalize_output=True)
    pages=(pg(0,'object','relation','a'),pg(1,'relation','object','a'),pg(2,'object','context','b'),pg(3,'relation','context','b'))
    prep=PreparedResonator(bank,fields[0],pages)
    return b,records,pairs,fit,cal,held,fields,prep


def pair_equal(a,b):
    assert a.operator_status==b.operator_status
    if a.hkb is None or b.hkb is None:assert a.hkb is b.hkb is None
    else:
        assert a.hkb.evidence==b.hkb.evidence and a.hkb.candidates==b.hkb.candidates
        assert replace(a.hkb.prediction,route='deep')==replace(b.hkb.prediction,route='deep') and a.hkb.query==b.hkb.query
    assert (a.resolution is None)==(b.resolution is None)
    if a.resolution is not None:
        assert a.resolution.values.dtype==b.resolution.values.dtype and a.resolution.values.shape==b.resolution.values.shape
        assert a.resolution.values.tobytes()==b.resolution.values.tobytes()
        assert a.resolution.selected==b.resolution.selected and a.frame_identity==b.frame_identity and a.gate_digest==b.gate_digest
    assert not a.execution_permitted and not b.execution_permitted


class HKBLeaseTests(unittest.TestCase):
    def setUp(self):
        self.body,self.records,self.pairs,fit,cal,self.held,self.frames,self.prep=typed_fixture()
        self.bridge=BoundOperatorReader(self.body,self.prep,fit,cal,cache_dependencies=True,journal_locality=True)
        self.handle=PreparedModelHandle(self.prep);self.x=HKBQueryLease(self.bridge,self.handle,enabled=True)
        self.base=HKBQueryLease(BoundOperatorReader(self.body,self.prep,fit,cal,cache_dependencies=True,journal_locality=True),self.handle)
        self.owner=object();self.epoch=object();self.q=self.held[0].forward;self.f=self.frames[0];self.g=np.array([.6,.4,0,0]);self.tok=self.x.begin(self.q,self.f,self.owner,self.epoch,10,stride=4)
    def read(self,t,*,g=None,f=None,q=None,token=None,owner=None,epoch=None):
        return self.x.read(q if q is not None else self.q,f if f is not None else self.f,g if g is not None else self.g,
            lease=self.tok if token is None else token,physical_owner=self.owner if owner is None else owner,physical_epoch=self.epoch if epoch is None else epoch,tick=t)
    def test_exact_changing_masks_and_weights_every_read_fresh(self):
        original=self.body.interact;seq=(self.g,[0,.2,.8,0],[.1,0,.2,.7],[.3,.1,0,.6]);hits=0
        with patch.object(self.body,'interact',wraps=original)as fresh:
            for i,g in enumerate(seq):
                a=self.read(10+4*i,g=g);b=self.base.read(self.q,self.f,g);pair_equal(a,b)
                self.assertEqual(a.path,'session');hits+=len(a.resolution.reused_pages)
                # existing bridge's strong full hypothesis (with trace)
                z=self.bridge.read(self.q,self.f,g)
                self.assertEqual(a.resolution.values.tobytes(),z.resonance.values.tobytes())
                self.assertEqual(a.hkb.evidence,z.hkb.evidence)
            self.assertEqual(fresh.call_count,3*len(seq))
        self.assertGreater(hits,0);self.assertLessEqual(self.x.payload_bytes,96)
        self.x.close();self.assertEqual(self.x.payload_bytes,0)
    def test_explicit_opt_in(self):
        self.assertFalse(self.base.active)
        with self.assertRaises(ValueError):self.base.begin(self.q,self.f,self.owner,self.epoch,10)
        self.assertEqual(self.base.read(self.q,self.f,self.g).path,'uncached')
    def test_source_change_and_explicit_rearm(self):
        self.read(10);a=self.read(14,f=self.frames[1]);pair_equal(a,self.base.read(self.q,self.frames[1],self.g))
        self.assertEqual(a.path,'fallback');self.assertEqual(a.reason,'query/source frame changed');self.assertFalse(self.x.active);self.assertEqual(self.x.payload_bytes,0)
        self.tok=self.x.begin(self.q,self.frames[1],self.owner,self.epoch,18)
        a=self.read(18,f=self.frames[1]);self.assertEqual(a.path,'session');self.assertEqual(a.resolution.reused_pages,())
    def test_wrong_owner_epoch_query_and_gap(self):
        for kw,reason in [({'owner':object()},'physical owner/epoch changed'),({'epoch':object()},'physical owner/epoch changed'),({'token':object()},'unknown query lease token'),({'q':self.held[1].forward},'query/source frame changed'),({},'unexpected physical tick/gap')]:
            if not self.x.active:self.tok=self.x.begin(self.q,self.f,self.owner,self.epoch,10,stride=4)
            self.read(10);a=self.read(15 if not kw else 14,**kw)
            self.assertEqual((a.path,a.reason),('fallback',reason));self.assertFalse(self.x.active);self.assertEqual(self.x.payload_bytes,0)
    def test_unrelated_epoch_fresh_fallback_and_revoke_dependency_refused(self):
        a=self.read(10);self.assertTrue(self.x.audit_current(a,self.f,self.g));r,b,c=self.records[-1]
        # Unrelated location and event; same identities already known by body.
        z=replace(r,context='evening',time=2,event=r.event+'-unrelated')
        receipt=self.body.write(observation_packet(z,'unrelated-source',b,c)).receipt
        u=self.read(14);pair_equal(u,self.base.read(self.q,self.f,self.g));self.assertEqual((u.path,u.reason),('fallback','HKB revision/owner epoch changed'))
        self.assertFalse(self.x.audit_current(a,self.f,self.g));self.assertEqual(self.x.payload_bytes,0)
        self.tok=self.x.begin(self.q,self.f,self.owner,self.epoch,18)
        self.read(18);self.body.revoke(self.pairs[0].pins[0]);v=self.read(19)
        pair_equal(v,self.base.read(self.q,self.f,self.g));self.assertEqual(v.operator_status,'stale_dependencies');self.assertIsNone(v.resolution);self.assertEqual(self.x.payload_bytes,0)
    def test_query_fact_conflict_and_no_cached_truth(self):
        a=self.read(10);r,b,c=self.records[4];other=replace(r,right=self.records[5][0].right,event=r.event+'-other')
        for g in ('other1','other2'):self.body.write(observation_packet(other,g,b,c))
        z=self.read(14);pair_equal(z,self.base.read(self.q,self.f,self.g));self.assertNotEqual(z.hkb.evidence,a.hkb.evidence)
        self.assertFalse(self.x.audit_current(a,self.f,self.g));self.assertEqual(self.x.payload_bytes,0)
    def test_model_generation_changed_refuse_not_old_baseline(self):
        self.read(10);self.handle.revise(self.prep,1);a=self.read(14)
        self.assertEqual(a.operator_status,'model_generation_refused');self.assertIsNone(a.resolution);self.assertFalse(self.x.active)
        with self.assertRaises(StaleSession):self.x.begin(self.q,self.f,self.owner,self.epoch,18)
    def test_invalid_gate_and_explicit_rollback(self):
        self.read(10)
        with self.assertRaises(ValueError):self.read(14,g=[1,0,0,-1])
        self.assertFalse(self.x.active);self.tok=self.x.begin(self.q,self.f,self.owner,self.epoch,10,stride=4);self.read(10)
        self.x.invalidate('native rollback');self.assertFalse(self.x.active);self.assertEqual(self.read(14).path,'fallback')
    def test_change_during_numeric_discards_stale_interaction(self):
        self.read(10);orig=self.x._lease.session.read;r,b,c=self.records[-1];z=replace(r,context='evening',time=2,event=r.event+'-racing')
        def mutate(*a,**kw):
            out=orig(*a,**kw);self.body.write(observation_packet(z,'racing',b,c));return out
        with patch.object(self.x._lease.session,'read',side_effect=mutate):y=self.read(14)
        self.assertEqual(y.operator_status,'changed_during_read');self.assertIsNone(y.hkb);self.assertIsNone(y.resolution);self.assertFalse(self.x.active)
    def test_tamper_and_foreign_receipt(self):
        a=self.read(10);self.assertTrue(self.x.audit_current(a,self.f,self.g));self.assertFalse(self.x.audit_current(replace(a,gate_digest='bad'),self.f,self.g))
        self.assertFalse(self.x.audit_current(replace(a,resolution=replace(a.resolution,values=a.resolution.values+1)),self.f,self.g))
        self.assertFalse(self.base.audit_current(a,self.f,self.g))
    def test_budget_refusal_before_even_cached_work(self):
        a=self.read(10);self.assertEqual(a.path,'session')
        s=self.x._lease.session
        with patch.object(s,'read',side_effect=AssertionError('budget must precede numerical work')):
            y=self.x.read(self.q,self.f,self.g,lease=self.tok,physical_owner=self.owner,physical_epoch=self.epoch,tick=14,budget=WorkBudget({'products':0}))
        self.assertEqual(y.operator_status,'budget_refused');self.assertIsNone(y.resolution);self.assertIsNotNone(y.hkb);self.assertFalse(self.x.active)
        tok=self.x.begin(self.q,self.f,self.owner,self.epoch,18)
        for t in (18,19):
            v=self.x.read(self.q,self.f,self.g,lease=tok,physical_owner=self.owner,physical_epoch=self.epoch,tick=t,budget=WorkBudget({'products':100000,'memory_macs':100000}))
            pair_equal(v,self.base.read(self.q,self.f,self.g));self.assertIsNotNone(v.work_quote)
    def test_tiny_payload_eviction_exact(self):
        self.x.close();self.x=HKBQueryLease(self.bridge,self.handle,enabled=True,payload_cap=48);self.tok=self.x.begin(self.q,self.f,self.owner,self.epoch,10,stride=4)
        ev=0
        for i,g in enumerate(([.6,.4,0,0],[0,.4,.6,0],[0,0,.4,.6],[.7,0,0,.3],[.6,.4,0,0])):
            a=self.read(10+4*i,g=g);pair_equal(a,self.base.read(self.q,self.f,g));ev+=a.resolution.evictions;self.assertLessEqual(self.x.payload_bytes,48)
        self.assertGreater(ev,0)
    def test_relevant_source_revision_refuses_or_returns_fresh_fact(self):
        old=self.read(10);r,b,a=self.records[4];i,v,w=a.rows[0];different=Field(((i,(v+1)%64,w),)+a.rows[1:])
        for pin in self.pairs[4].pins:self.body.write(observation_packet(r,pin[2],b,different,revision=1),expected_prior=0)
        y=self.read(14);pair_equal(y,self.base.read(self.q,self.f,self.g));self.assertEqual(y.path,'fallback');self.assertNotEqual(y.hkb.evidence,old.hkb.evidence);self.assertFalse(self.x.audit_current(old,self.f,self.g))
        self.tok=self.x.begin(self.q,self.f,self.owner,self.epoch,18);self.read(18)
        r,b,a=self.records[0];i,v,w=a.rows[0];different=Field(((i,(v+1)%64,w),)+a.rows[1:])
        self.body.write(observation_packet(r,self.pairs[0].pins[0][2],b,different,revision=1),expected_prior=0)
        z=self.read(19);pair_equal(z,self.base.read(self.q,self.f,self.g));self.assertEqual(z.operator_status,'stale_dependencies');self.assertIsNone(z.resolution)
    def test_fresh_binding_after_actual_model_weights_change(self):
        old=self.read(10);newprep=PreparedResonator(self.prep._bank,self.f,tuple(ZonePage(p.program,p.memory*1.1,normalize_output=p.normalize_output)for p in self.prep._pages))
        gen=self.handle.revise(newprep,1);y=self.read(14);self.assertEqual(y.operator_status,'model_generation_refused');self.assertFalse(self.x.active)
        fit=[d.packet for d in self.bridge._deps[:2]];cal=[d.packet for d in self.bridge._deps[2:]]
        newbridge=BoundOperatorReader(self.body,newprep,fit,cal);new=HKBQueryLease(newbridge,self.handle,enabled=True)
        with new.query(self.q,self.f,self.owner,self.epoch,20)as token:
            v=new.read(self.q,self.f,self.g,lease=token,physical_owner=self.owner,physical_epoch=self.epoch,tick=20)
            self.assertEqual(v.generation,1);self.assertEqual(v.resolution.values.tobytes(),newprep.read(self.f,self.g,trace=False).values.tobytes());self.assertNotEqual(v.resolution.values.tobytes(),old.resolution.values.tobytes())
        self.assertFalse(new.active)
    def test_context_exception_and_dependency_binding_mutation(self):
        self.x.close()
        with self.assertRaises(RuntimeError):
            with self.x.query(self.q,self.f,self.owner,self.epoch,20):raise RuntimeError('caller exception')
        self.assertFalse(self.x.active);self.tok=self.x.begin(self.q,self.f,self.owner,self.epoch,10);self.read(10)
        with patch.object(self.bridge,'_deps',tuple(list(self.bridge._deps))):
            a=self.read(11);self.assertEqual(a.operator_status,'evidence_binding_refused');self.assertIsNone(a.resolution)
        self.assertFalse(self.x.active)
if __name__=='__main__':unittest.main()
