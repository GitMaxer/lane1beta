import hashlib
import json
import unittest
from dataclasses import replace
from neuroenergetic_arbitration import Arbiter,Config,MODES,context_of
from neuroenergetic_meta_memory import Domain,MemoryPolicy,export_memory,load_memory

D=Domain("impl-a","runtime-a","cpu-a","1","exact-ep")
T=10**12
C=context_of(32,2,3,64,.8,.7,1.)
C2=context_of(32,2,3,64,0.,.92,.1)
COST=dict(full=1000,always=500,periodic=800,reserved=900)

def step(a,c=C,cost=COST):
    d=a.choose(c,64)
    a.observe(d,int(cost[d.mode]*64))
    return d

def calibrated(config=Config(),context=C,cost=COST,policy=MemoryPolicy(anchor_samples=1)):
    a=Arbiter(config)
    for _ in range(24):step(a,context,cost)
    return a,export_memory(a,D,"test-calibration",now_ns=T,memory_policy=policy)

def load(b,config=Config(),policy=MemoryPolicy(anchor_samples=1),**kw):
    return load_memory(b,D,config,policy,now_ns=kw.pop("now_ns",T+1),**kw)

def resign(x):
    x["sha256"]=hashlib.sha256(json.dumps(x["payload"],sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return json.dumps(x,sort_keys=True,separators=(",",":")).encode()

class MetaMemoryTests(unittest.TestCase):
    def test_roundtrip_anchor_candidate_and_lease(self):
        old,b=calibrated()
        l=load(b);a=l.controller
        self.assertEqual(l.reason,"loaded");self.assertEqual(l.contexts,1)
        self.assertEqual(a.exploration,old.exploration)
        self.assertEqual(step(a).reason,"memory_anchor")
        self.assertEqual(step(a).reason,"memory_candidate")
        d=step(a);self.assertEqual((d.mode,d.reason),("always","memory_lease"))
        self.assertEqual(a.exploration,old.exploration)
        self.assertEqual(a.validations,1)
        self.assertEqual(a.history[0]["serial"],0)

    def test_full_incumbent_anchor(self):
        cost=dict(full=500,always=1000,periodic=900,reserved=800)
        _,b=calibrated(cost=cost);a=load(b).controller
        self.assertEqual(step(a,cost=cost).reason,"memory_anchor")
        self.assertEqual(step(a,cost=cost).reason,"memory_lease")
        self.assertEqual(a.history[-1]["mode"],"full")

    def test_anchor_shift(self):
        old,b=calibrated();a=load(b).controller
        d=a.choose(C,64);a.observe(d,3000*64)
        self.assertNotIn(C,a.warm)
        self.assertEqual(a.events[-1]["reason"],"anchor_mismatch")
        self.assertEqual(step(a).reason,"baseline_missing")
        self.assertEqual(a.exploration,old.exploration)

    def test_candidate_loses_relative_benefit(self):
        _,b=calibrated();a=load(b).controller
        step(a)
        d=a.choose(C,64);self.assertEqual(d.reason,"memory_candidate")
        a.observe(d,1200*64)
        self.assertEqual(a.events[-1]["reason"],"candidate_mismatch")
        self.assertNotIn(C,a.warm)

    def test_memory_ttl_and_age(self):
        _,b=calibrated()
        self.assertEqual(load(b,now_ns=T-1).reason,"future_timestamp")
        p=MemoryPolicy(ttl_seconds=1,anchor_samples=1)
        old,b_short=calibrated(policy=p)
        expired=load(b_short,policy=p,now_ns=T+2*10**9)
        self.assertEqual(expired.reason,"ttl_expired")
        self.assertEqual(expired.samples,0)
        self.assertEqual(expired.controller.exploration,old.exploration)
        r=load(b,gap=64);self.assertEqual(r.reason,"no_fresh_context")
        self.assertEqual(step(r.controller).reason,"baseline_missing")

    def test_domain_and_config_mismatch(self):
        _,b=calibrated()
        self.assertEqual(load_memory(b,replace(D,hardware="cpu-b"),now_ns=T+1).reason,"domain_mismatch")
        self.assertEqual(load(b,config=Config(window=4)).reason,"config_mismatch")

    def test_corruption_and_schema(self):
        _,b=calibrated()
        x=json.loads(b);x["payload"]["producer"]="changed"
        self.assertEqual(load(json.dumps(x).encode()).reason,"checksum_mismatch")
        x=json.loads(b);x["schema"]=1
        self.assertEqual(load(json.dumps(x).encode()).reason,"schema_version")
        self.assertEqual(load(b'{"schema":1,"schema":1}').reason,"invalid_memory")
        self.assertEqual(load(b"x"*1_048_577).reason,"size_or_type")

    def test_recomputed_checksum_invalid_samples(self):
        _,b=calibrated()
        x=json.loads(b);x["payload"]["cells"][0]["samples"]["full"][0][1]=True
        self.assertEqual(load(resign(x)).reason,"invalid_memory")
        x=json.loads(b);x["payload"]["cells"][0]["exploration"]=0
        self.assertEqual(load(resign(x)).reason,"invalid_memory")

    def test_budget_not_replenished(self):
        cfg=Config(global_exploration=6,per_context_exploration=6)
        old,b=calibrated(cfg);a=load(b,cfg).controller
        self.assertEqual(old.exploration,6)
        step(a)
        d=step(a);self.assertEqual(d.reason,"memory_candidate")
        self.assertEqual(a.exploration,6)
        self.assertEqual(a.validations,1)
        self.assertEqual(step(a).reason,"memory_lease")

    def test_validation_budget_and_policy_persist(self):
        cfg=Config(global_exploration=6,per_context_exploration=6)
        policy=MemoryPolicy(anchor_samples=1,max_validations=1,per_context_validations=1)
        old,_=calibrated(cfg)
        b=export_memory(old,D,"validation-source",now_ns=T,memory_policy=policy)
        a=load(b,cfg,policy=policy).controller
        step(a);step(a);step(a)
        self.assertEqual(a.validations,1)
        second=export_memory(a,D,"target",now_ns=T+500)
        loaded=load(second,cfg,policy=policy,now_ns=T+501)
        c=loaded.controller
        self.assertEqual(c.validations,1)
        step(c);d=step(c)
        self.assertNotEqual(d.reason,"memory_candidate")
        self.assertTrue(any(e["reason"]=="memory_validation_budget_exhausted" for e in c.events))
        self.assertEqual(c.validations,1)
        self.assertEqual(load(second,cfg,policy=replace(policy,max_validations=2),now_ns=T+501).reason,
                         "memory_policy_mismatch")

    def test_lease_expiry_and_drift(self):
        p=MemoryPolicy(lease_visits=1,anchor_samples=1)
        _,b=calibrated(policy=p);a=load(b,policy=p).controller
        step(a);step(a);step(a)
        d=step(a);self.assertNotEqual(d.reason,"memory_lease")
        self.assertTrue(any(e["reason"]=="lease_expired" for e in a.events))
        _,b=calibrated();a=load(b).controller;step(a);step(a)
        for _ in range(2):step(a,cost=dict.fromkeys(MODES,3000))
        self.assertNotIn(C,a.warm)
        self.assertTrue(any(e["reason"]=="target_drift" for e in a.events))

    def test_unknown_context_cold(self):
        _,b=calibrated();a=load(b).controller
        self.assertEqual(step(a,C2).reason,"baseline_missing")
        self.assertIn(C,a.warm)

    def test_provenance_parent_and_no_ttl_refresh(self):
        p=MemoryPolicy(ttl_seconds=1,anchor_samples=1)
        _,b=calibrated(policy=p);a=load(b,policy=p).controller
        step(a);step(a)
        second=export_memory(a,D,"target",now_ns=T+500)
        e=json.loads(second)
        self.assertEqual(e["payload"]["parent_digest"],json.loads(b)["sha256"])
        self.assertEqual(e["payload"]["origin_ns"],T)
        self.assertEqual(load(second,policy=p,now_ns=T+10**9+1).reason,"ttl_expired")

    def test_two_anchors_and_successive_transfer(self):
        _,b=calibrated(policy=MemoryPolicy())
        a=load(b,policy=MemoryPolicy()).controller
        self.assertEqual(step(a).reason,"memory_anchor")
        self.assertEqual(step(a).reason,"memory_anchor")
        self.assertEqual(step(a).reason,"memory_candidate")
        for _ in range(10):self.assertEqual(step(a).reason,"memory_lease")
        second=export_memory(a,D,"target",now_ns=T+500)
        c=load(second,policy=MemoryPolicy(),now_ns=T+501).controller
        self.assertEqual(step(c).reason,"memory_anchor")
        self.assertEqual(step(c).reason,"memory_anchor")
        self.assertEqual(step(c).reason,"memory_candidate")
        self.assertEqual(step(c).reason,"memory_lease")

    def test_all_policy_fields_are_pinned(self):
        p=MemoryPolicy(ttl_seconds=1,lease_visits=1,anchor_ratio=1.1,anchor_samples=2,
                       max_validations=1,per_context_validations=1)
        _,b=calibrated(policy=p)
        for relaxed in (replace(p,ttl_seconds=86400),replace(p,lease_visits=128),
                        replace(p,anchor_ratio=3),replace(p,anchor_samples=1),
                        replace(p,max_validations=2),replace(p,per_context_validations=2)):
            r=load(b,policy=relaxed,now_ns=T+2*10**9)
            self.assertEqual(r.reason,"memory_policy_mismatch")
            self.assertEqual(r.contexts,0)
        x=json.loads(b);x["schema"]=2
        self.assertEqual(load(resign(x),policy=p).reason,"schema_version")

    def test_expired_lineage_keeps_both_ledgers(self):
        cfg=Config(global_exploration=6,per_context_exploration=6)
        p=MemoryPolicy(ttl_seconds=1,anchor_samples=1,max_validations=1,per_context_validations=1)
        _,b=calibrated(cfg,policy=p)
        a=load(b,cfg,policy=p).controller
        step(a);step(a);step(a)
        b=export_memory(a,D,"expiring",now_ns=T+500)
        expired=load(b,cfg,policy=p,now_ns=T+10**9+1)
        self.assertEqual(expired.reason,"ttl_expired")
        self.assertEqual((expired.controller.exploration,expired.controller.validations),(6,1))
        self.assertEqual(expired.controller.validation_by_context[C],1)
        self.assertFalse(expired.controller.warm)
        self.assertEqual(expired.samples,0)
        self.assertFalse(step(expired.controller).exploratory)

    def test_export_pending_and_empty(self):
        a=Arbiter()
        with self.assertRaises(ValueError):export_memory(a,D,"empty",now_ns=T)
        a.choose(C,64)
        with self.assertRaises(ValueError):export_memory(a,D,"pending",now_ns=T)

if __name__=="__main__":unittest.main()
