import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
import torch

from knowledge_core import KnowledgeCore, Evidence, Cue
from address import AddressAuthority, Request, Span
from bank import ContextBank
from writer import ReadoutBanks, ReadoutMath
from pilot_scope import capture_bank
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.organism.trainer_handoff import data_sha256

ROLES=("agent","partner","context","relation")
Q=np.eye(64,dtype=np.float32)[0]

def row(k, scope, occurrence, values, groups=("group-a","group-b"), polarity=1):
    for i, group in enumerate(groups):
        k.observe(Evidence(scope,f"{scope}:{occurrence}:{i}",occurrence,f"w{i}",group,-1,
                           "append",tuple(zip(k.roles,values)),polarity))

def request(k,scope,values,order=(0,1,2,3),focus="agent",prefix=b"",register=True):
    # Controlled authored source metadata; no answer or response labels.
    raw=prefix; offsets={}
    for i in order:
        raw+=b"|"; start=len(raw); raw+=values[i].encode("utf8"); offsets[i]=(start,len(raw))
    qid=sha256(raw).hexdigest();spans=[]
    for i in order:
        role=k.roles[i]; identity=values[i]
        proof=tuple((f"cue:{scope}:{qid}:{role}:{j}",f"input-{j}") for j in (0,1))
        if register:
            for event,group in proof:k.observe_cue(scope,qid,role,identity,event,group)
        spans.append(Span(Cue(role,identity,proof,qid),*offsets[i]))
    return Request(scope,raw,focus,tuple(spans))

def fixture(seed=1):
    k=KnowledgeCore(ROLES);rng=np.random.default_rng(seed)
    for n in ("Ada","Mia","Ivy","Leo","Noa","north","south","sends","receives"):
        k.add_anchor(n,rng.normal(size=64))
    return k

def owner(seed=1):
    return DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=seed)

def write(b,o,r,q=Q):
    s=b.prepare(o,r,q)
    if s is None:return None
    b.commit(o,s);return s

class ContextTests(unittest.TestCase):
    def setUp(self):
        self.k=fixture();self.a=AddressAuthority(self.k);self.o=owner();self.b=ContextBank(self.o,self.a,capacity=32)
        self.x=("Ada","Mia","north","sends");self.y=("Ada","Ivy","north","sends")
        row(self.k,"world","x",self.x);row(self.k,"world","y",self.y)
        self.rx=request(self.k,"world",self.x);self.ry=request(self.k,"world",self.y)

    def test_exact_input_axes_and_surface_order(self):
        x=self.a.qualify(self.rx);y=self.a.qualify(self.ry)
        self.assertEqual(x.status,"observed");self.assertNotEqual(x.address,y.address)
        p=request(self.k,"world",self.x,(3,1,0,2),prefix=b"other wrapper")
        self.assertEqual(self.a.qualify(p).address,x.address)
        self.assertNotEqual(self.a.qualify(replace(p,focus="partner")).address,x.address)
        self.assertFalse(x.execution_permitted)

    def test_actual_native_same_q_separate_then_read(self):
        p0=write(self.b,self.o,self.rx);p1=write(self.b,self.o,self.ry)
        self.assertEqual((p0.status,p0.row,p1.status,p1.row),("APPEND",0,"APPEND",1))
        self.assertEqual(self.b.read(self.o,self.rx,Q).row,0)
        self.assertEqual(self.b.read(self.o,self.ry,Q).row,1)
        _,bank,_=self.b.snapshot(self.o)
        self.assertTrue(torch.equal(bank.w_ca3_attractors[0],bank.w_ca3_attractors[1]))
        self.assertFalse(torch.equal(bank.w_ca3_sdr[0],bank.w_ca3_sdr[1]))
        self.assertEqual(len(self.o.w_ca3_attractors),0)

    def test_same_context_paraphrase_exact_singleton_merge(self):
        write(self.b,self.o,self.rx);write(self.b,self.o,self.ry)
        _,prior,_=self.b.snapshot(self.o)
        p=request(self.k,"world",self.x,(3,0,2,1),prefix=b"wrapper")
        ref=prior.clone([0])
        ReadoutBanks._imprint_ca3_pole(ref,torch.from_numpy(Q.copy()),list(p.raw),[],1.)
        s=write(self.b,self.o,p);self.assertEqual((s.status,s.row),("MERGE",0))
        _,after,_=self.b.snapshot(self.o)
        for fld in ("w_ca3_attractors","w_ca3_sdr","w_ca3_salience"):
            self.assertTrue(torch.equal(getattr(after,fld)[0],getattr(ref,fld)[0]))
            self.assertTrue(torch.equal(getattr(after,fld)[1],getattr(prior,fld)[1]))
        self.assertTrue(torch.equal(after.sdr_column_usage,ref.sdr_column_usage))

    def test_same_scope_same_focus_context_relation_are_independent(self):
        variants=(self.x,("Ada","Mia","south","sends"),("Ada","Mia","north","receives"))
        for i,v in enumerate(variants[1:]): row(self.k,"world",f"v{i}",v)
        reqs=[request(self.k,"world",v)for v in variants]
        self.assertEqual([write(self.b,self.o,r).row for r in reqs],[0,1,2])
        self.assertEqual([self.b.read(self.o,r,Q).row for r in reqs],[0,1,2])
        self.assertEqual(len({self.a.qualify(r).address.digest for r in reqs}),3)

    def test_revocation_and_stale_stage_dont_touch_other_row(self):
        write(self.b,self.o,self.rx);write(self.b,self.o,self.ry)
        pending=self.b.prepare(self.o,self.rx,Q);old=self.b.snapshot(self.o)[1].digest()
        self.k.observe(Evidence("world","retract-x","x","w0","group-a",0,"retract"))
        with self.assertRaises(ValueError):self.b.commit(self.o,pending)
        self.assertEqual(self.b.snapshot(self.o)[1].digest(),old)
        self.assertEqual(self.b.read(self.o,self.rx,Q).status,"insufficient_evidence")
        self.assertEqual(self.b.read(self.o,self.ry,Q).row,1)
        self.k.observe(Evidence("world","x-new","x","w2","group-a",-1,"append",
                               tuple(zip(ROLES,self.x))))
        self.assertEqual(self.b.read(self.o,self.rx,Q).status,"no_current_pole")
        self.assertEqual(write(self.b,self.o,self.rx).row,2) # no silent re-pin

    def test_unknown_negative_weak_conflict(self):
        n=("Ada","Leo","south","receives");r=request(self.k,"world",n)
        self.assertEqual(self.a.qualify(r).status,"unknown")
        row(self.k,"world","neg",n,polarity=-1)
        self.assertEqual(self.a.qualify(r).status,"observed_negative")
        row(self.k,"world","yes",n)
        self.assertEqual(self.a.qualify(r).status,"conflict")
        w=("Noa","Mia","south","sends");row(self.k,"world","weak",w,groups=("same","same"))
        self.assertEqual(self.a.qualify(request(self.k,"world",w)).status,"insufficient_evidence")
        self.assertIsNone(self.b.prepare(self.o,r,Q))

    def test_partial_wrong_span_forgery(self):
        s=self.rx.spans[0]
        self.assertEqual(self.a.qualify(replace(self.rx,raw=b"X"+self.rx.raw)).status,"invalid_literal_span")
        self.assertNotEqual(self.a.qualify(replace(self.rx,spans=self.rx.spans[:-1])).status,"observed")
        fake=replace(s,cue=replace(s.cue,witnesses=(("x","a"),("y","b"))))
        self.assertEqual(self.a.qualify(replace(self.rx,spans=(fake,)+self.rx.spans[1:])).status,"unqualified_input_cue")
        self.assertNotEqual(self.a.qualify(replace(self.rx,scope="foreign")).status,"observed")

    def test_partial_schema_refuses_distinct_hidden_variant(self):
        authority=AddressAuthority(self.k,("agent","context","relation"))
        partial=replace(self.rx,spans=tuple(s for s in self.rx.spans if s.cue.role!="partner"))
        self.assertEqual(authority.qualify(partial).status,"ambiguous")

    def test_failure_capacity_forged_and_replay(self):
        c=ContextBank(self.o,self.a,1);before=c.snapshot(self.o)[1].digest()
        with self.assertRaises(RuntimeError):c.prepare(self.o,self.rx,Q,inject_failure=True)
        self.assertEqual(c.snapshot(self.o)[1].digest(),before)
        s=c.prepare(self.o,self.rx,Q)
        with self.assertRaises(ValueError):c.commit(self.o,replace(s))
        self.assertEqual(c.commit(self.o,s),0)
        with self.assertRaises(ValueError):c.commit(self.o,s)
        self.assertIsNone(c.prepare(self.o,self.ry,Q))
        c.close()
        with self.assertRaises(ValueError):c.read(self.o,self.rx,Q)

    def test_owner_and_stage_mutation_refusal(self):
        with self.assertRaises(ValueError):self.b.read(owner(2),self.rx,Q)
        p=self.b.prepare(self.o,self.rx,Q);p.bank.w_ca3_sdr[0,0]+=1
        with self.assertRaises(ValueError):self.b.commit(self.o,p)
        self.assertEqual(self.b.snapshot(self.o)[0],0)

    def test_external_native_bank_mutation_refused(self):
        p=self.b.prepare(self.o,self.rx,Q)
        self.o.sdr_column_usage[0]+=1
        with self.assertRaises(ValueError):self.b.commit(self.o,p)
        with self.assertRaises(ValueError):self.b.read(self.o,self.rx,Q)

    def test_same_scope_equal_vectors_never_equal_opaque_identity(self):
        self.k.add_anchor("equal1",np.ones(64));self.k.add_anchor("equal2",np.ones(64))
        a=("equal1","Mia","north","sends");b=("equal2","Mia","north","sends")
        row(self.k,"world","eq1",a);row(self.k,"world","eq2",b)
        x=request(self.k,"world",a);y=request(self.k,"world",b)
        self.assertNotEqual(self.a.qualify(x).address,self.a.qualify(y).address)
        self.assertEqual((write(self.b,self.o,x).row,write(self.b,self.o,y).row),(0,1))

    def test_index_no_cross_witness_join_and_scope_epoch_guard(self):
        # Post intersection includes a candidate with a conjunction spread
        # across two conflicting witnesses, but no actual complete match.
        fake=("Ada","Leo","north","sends")
        self.k.observe(Evidence("world","split-a","split","wa","ga",-1,"append",
                               tuple(zip(ROLES,("Ada","Mia","north","sends")))))
        self.k.observe(Evidence("world","split-b","split","wb","gb",-1,"append",
                               tuple(zip(ROLES,("Noa","Leo","north","sends")))))
        r=request(self.k,"world",fake)
        self.assertEqual(self.a.qualify(r).status,"unknown")
        self.assertEqual(self.a.qualify(r),self.a.qualify(r,use_index=False))
        self.assertEqual(self.a.qualify(self.rx),self.a.qualify(self.rx,use_index=False))
        from witness_fabric import WitnessEvent
        self.k.witnesses.apply(WitnessEvent("world","unscoped","intruder","w","g",-1,"append",()))
        self.assertEqual(self.a.qualify(self.rx).status,"unscoped_source_mutation")

if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
