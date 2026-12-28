"""Actual native episode stores + independent temporal oracle, no native output substitution."""
from dataclasses import replace
import random

import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import Claim, NativeKnowledgeJournal

KEY = ("instrument", "calibration", "lab")
OTHER = ("instrument2", "calibration", "lab")


class Fixture:
    def __init__(self, cap=64, **limits):
        self.h = DualHippocampus(HippocampusCfg(n_ec=32, n_dg=96, n_ca3=64),
                                input_dim=32, seed=587).episodic
        self.d = self.h.vsa_dht
        self.d.shard_capacity = cap
        self.w = VersionedExactDHT(self.d, scope="a"*64, quiescent=True)
        self.j = NativeKnowledgeJournal(self.h, self.w, expected_revision=self.w.revision,
                                        quiescent=True, **limits)
        self.generator = torch.Generator().manual_seed(587)
        self.ticks = 0

    def write(self, source, value, key=KEY, begin=0, end=None, operation="assert", previous=None):
        self.ticks += 1
        e = self.d.next_ep_id
        digest = data_sha256(("external observation fixture", source, key, value, e, operation))
        u = self.h.step(torch.rand(1,32,generator=self.generator), ach=.7, adenosine=.1, learn=False)
        old, before = self.w.revision, set(self.d.episodes_vsa)
        assert self.h.store_episode(u.ec, u.dg, u.ca3, .5, .2, context=self.h._context_ema,
            language_payload={"query":u.ca3.flatten(), "target_ids":[value], "key":f"observation-{e}"},
            chronology={"source_sha256":digest,"trajectory_id":source,"step":0,
                        "tick":self.ticks,"previous_tick":None})
        after = set(self.d.episodes_vsa)
        self.w.refresh(self.d,expected_revision=old,added=tuple(sorted(after-before)),
                       removed=tuple(sorted(before-after)))
        c = Claim(key,source,begin,end,operation,previous,e,digest)
        return c

    def item(self, c, k=64):
        q = self.d.episode_slot_codes[c.native_episode_id]
        return c,q,self.w.query(self.d,q,expected_revision=self.w.revision,top_k=k)

    def commit(self,*claims):
        before = data_sha256(export_runtime_tree(self.h))
        rng = torch.get_rng_state().clone()
        rows = self.j.commit(tuple(self.item(c) for c in claims),
                             expected_head=self.j.head,expected_revision=self.w.revision)
        assert data_sha256(export_runtime_tree(self.h)) == before
        assert torch.equal(rng,torch.get_rng_state())
        return rows

    def project(self, t, tx=None, key=KEY):
        return self.j.project(key,valid_at=t,known_at=self.j.transaction if tx is None else tx,
                              expected_head=self.j.head)

    def qualify(self, e, t=0, key=KEY, k=64):
        q = self.d.episode_slot_codes[e]
        r = self.w.query(self.d,q,expected_revision=self.w.revision,top_k=k)
        before = data_sha256(export_runtime_tree(self.h))
        result = self.j.qualify(key,q,r,valid_at=t,expected_head=self.j.head,
                                expected_revision=self.w.revision)
        assert self.j.validate_eligibility(q,r,result)
        assert data_sha256(export_runtime_tree(self.h)) == before
        assert set(result.eligible_ids) <= {x[0] for x in r.hits}
        assert not result.execution_permitted
        return result,q,r

    def retract_dht(self, e):
        old = self.w.revision
        self.d._evict_episode(e)
        self.w.refresh(self.d,expected_revision=old,added=(),removed=(e,))


def test_bitemporal_backdated_correction_half_open_and_historical_knowledge():
    f=Fixture()
    a,=f.commit(f.write("A",17))
    b,=f.commit(f.write("A",18,begin=4,end=10,previous=a.version_sha256))
    assert f.project(5,1).value_sha256==a.value_sha256
    assert f.project(3).value_sha256==a.value_sha256
    assert f.project(4).value_sha256==b.value_sha256
    assert f.project(9).value_sha256==b.value_sha256
    assert f.project(10).value_sha256==a.value_sha256
    assert f.project(2,0).status=="unknown"
    assert f.project(5).versions==(b.version_sha256,)
    assert f.qualify(b.claim.native_episode_id,5)[0].eligible_ids==(b.claim.native_episode_id,)
    assert f.qualify(a.claim.native_episode_id,3)[0].eligible_ids==(a.claim.native_episode_id,)


def test_independent_source_conflict_agreement_withdrawal_and_no_old_fallback():
    f=Fixture()
    a,=f.commit(f.write("A",17))
    b,=f.commit(f.write("B",18))
    assert f.project(0).status=="conflict"
    assert f.qualify(1)[0].status=="conflict"
    c,=f.commit(f.write("A",18,previous=a.version_sha256))
    r,_,_=f.qualify(c.claim.native_episode_id)
    assert r.status=="eligible_agreement" and set(r.eligible_ids)=={1,2}
    d,=f.commit(f.write("B",91,operation="retract",previous=b.version_sha256))
    assert f.project(0).status=="agreement"
    assert f.qualify(2)[0].eligible_ids==(2,)
    e,=f.commit(f.write("A",92,operation="retract",previous=c.version_sha256))
    assert f.project(0).status=="withdrawn"
    assert f.qualify(4)[0].eligible_ids==()
    f.retract_dht(e.claim.native_episode_id)
    assert f.project(0).status=="withdrawn"
    assert f.qualify(3)[0].status=="binding_unavailable"
    assert f.project(0,2).status=="conflict"


def test_replay_payload_mutation_refusal_even_when_dht_unchanged():
    f=Fixture()
    a,=f.commit(f.write("A",17))
    r,q,receipt=f.qualify(0)
    f.h.episodes[0][5]["target_ids"][0]=19
    assert f.w.current(f.d,f.w.revision)
    assert f.qualify(0)[0].status=="binding_unavailable"
    with pytest.raises(ValueError):f.j.validate_eligibility(q,receipt,r)


def test_atomic_batch_cas_source_mismatch_forgery_and_consumption():
    f=Fixture()
    a=f.write("A",17); b=f.write("B",18)
    good=f.item(a); bad=f.item(replace(b,source="C"))
    head=f.j.head; state=data_sha256(export_runtime_tree(f.h))
    with pytest.raises(ValueError,match="trajectory"):
        f.j.commit((good,bad),expected_head=head,expected_revision=f.w.revision)
    assert f.j.head==head and f.j.rows==() and f.j.transaction==0
    assert data_sha256(export_runtime_tree(f.h))==state
    bad=(b,*f.item(b)[1:]);bad=(bad[0],bad[1],replace(bad[2],hits=()))
    with pytest.raises(ValueError):f.j.commit((good,bad),expected_head=head,expected_revision=f.w.revision)
    assert f.j.rows==()
    rows=f.commit(a,b)
    assert len(rows)==2 and all(r.transaction==1 for r in rows) and f.j.transaction==1
    with pytest.raises(ValueError,match="head"):
        f.j.commit((good,),expected_head=head,expected_revision=f.w.revision)
    with pytest.raises(ValueError,match="consumed"):
        f.commit(replace(a,key=OTHER))
    c=f.write("A",18,previous=rows[0].version_sha256)
    with pytest.raises(ValueError,match="predecessor"):f.commit(replace(c,previous=rows[1].version_sha256))


def test_receipt_not_recalled_stale_native_and_stale_journal():
    f=Fixture()
    a,=f.commit(f.write("A",17))
    b,=f.commit(f.write("B",17))
    r,q,receipt=f.qualify(1,k=1)
    assert r.status=="not_recalled" and r.eligible_ids==()
    old,q,receipt=f.qualify(1)
    c=f.write("C",18,key=OTHER)
    with pytest.raises(ValueError,match="window"):f.j.validate_eligibility(q,receipt,old)
    good,q,receipt=f.qualify(1)
    f.commit(c)
    with pytest.raises(ValueError,match="head"):f.j.validate_eligibility(q,receipt,good)
    current,q,receipt=f.qualify(1)
    with pytest.raises(ValueError):f.j.validate_eligibility(q,receipt,replace(current,eligible_ids=(999,)))


def test_eviction_never_resurrects_predecessor_and_history_stays():
    f=Fixture(cap=4)
    a,=f.commit(f.write("A",17))
    b,=f.commit(f.write("A",18,previous=a.version_sha256))
    f.retract_dht(1)
    assert f.project(0).versions==(b.version_sha256,)
    assert f.qualify(0)[0].status=="binding_unavailable"
    for i in range(8):f.write(f"background{i}",100+i,key=OTHER)
    assert f.project(0,1).versions==(a.version_sha256,)
    assert f.project(0).versions==(b.version_sha256,)
    current=max(f.d.episodes_vsa)
    assert f.qualify(current)[0].eligible_ids==()


def test_source_and_history_budget_invalid_clock_and_retract_without_prior():
    f=Fixture(max_rows=2,max_sources_per_key=1,max_batch=1)
    a=f.write("A",1)
    with pytest.raises(ValueError,match="previous"):f.commit(replace(a,operation="retract"))
    a,=f.commit(a)
    b=f.write("B",2)
    with pytest.raises(ValueError,match="source budget"):f.commit(b)
    c=f.write("A",3,previous=a.version_sha256)
    f.commit(c)
    with pytest.raises(ValueError,match="history"):f.commit(b)
    for t,tx in [(True,1),(0,3),(-1,1)]:
        with pytest.raises(ValueError):f.project(t,tx)


def test_native_source_fingerprint_chronology_duplicate_missing_context_and_close():
    f=Fixture()
    a=f.write("A",17)
    f.h.episodes[0][5]["query_context"]=None
    with pytest.raises(ValueError):f.commit(a)
    f=Fixture();a,=f.commit(f.write("A",17))
    old=f.w.revision;f.w.close(f.d,expected_revision=old)
    assert f.project(0).value_sha256==a.value_sha256
    with pytest.raises(ValueError,match="window"):f.j.qualify(KEY,(),None,valid_at=0,expected_head=f.j.head,expected_revision=old)


def test_random_bitemporal_index_against_independent_forward_oracle():
    f=Fixture(cap=64)
    rng=random.Random(587)
    heads={}; log=[]
    for i in range(24):
        source=rng.choice(("A","B","C")); key=rng.choice((KEY,OTHER))
        start=rng.randrange(8); end=start+rng.randrange(1,5) if rng.random()<.7 else None
        prior=heads.get((key,source)); op="retract" if prior and rng.random()<.3 else "assert"
        val=rng.randrange(4)+17
        c=f.write(source,val,key,start,end,op,prior)
        r,=f.commit(c);heads[key,source]=r.version_sha256
        log.append((c,r.version_sha256,i+1,val))
    for k in (KEY,OTHER):
        for t in range(12):
            for tx in range(25):
                oracle={}
                for c,vid,at,val in log:
                    if c.key==k and at<=tx and c.valid_from<=t and (c.valid_to is None or t<c.valid_to):
                        oracle[c.source]=(vid,None if c.operation=="retract" else val)
                vals={v for _,v in oracle.values() if v is not None}
                s="unknown" if not oracle else "withdrawn" if not vals else "agreement" if len(vals)==1 else "conflict"
                p=f.project(t,tx,k)
                assert p.status==s and p.versions==tuple(oracle[x][0] for x in sorted(oracle))
                assert p.value_sha256==(data_sha256((next(iter(vals)),)) if s=="agreement" else None)


def test_historical_chronology_cannot_be_reused_after_actual_replay_eviction():
    f=Fixture(cap=16)
    f.h.max_episodes=1
    a,=f.commit(f.write("A",17))
    assert len(f.h.episodes)==1
    f.write("background",18,key=OTHER)
    assert all(e[5].get("dht_episode_id")!=0 for e in f.h.episodes)
    d=f.d;h=f.h;old=f.w.revision;ids=set(d.episodes_vsa);eid=d.next_ep_id
    u=h.step(torch.rand(1,32,generator=f.generator),ach=.7,adenosine=.1,learn=False)
    assert h.store_episode(u.ec,u.dg,u.ca3,.5,.2,context=h._context_ema,
        language_payload={"query":u.ca3.flatten(),"target_ids":[19],"key":"reused-chronology"},
        chronology={"source_sha256":a.claim.source_sha256,"trajectory_id":"A","step":0,
                    "tick":4,"previous_tick":None})
    after=set(d.episodes_vsa)
    f.w.refresh(d,expected_revision=old,added=tuple(sorted(after-ids)),removed=tuple(sorted(ids-after)))
    c=Claim(KEY,"A",0,None,"assert",a.version_sha256,eid,a.claim.source_sha256)
    head=f.j.head
    with pytest.raises(ValueError,match="historical chronology"):f.commit(c)
    assert f.j.head==head and f.j.rows==(a,)


def test_data_only_audit_external_pin_and_tamper_checks_even_after_close():
    from tools.probes.deep_research.native_knowledge_journal import verify_audit
    f=Fixture()
    a=f.write("A",17); b=f.write("B",18)
    a,b=f.commit(a,b)
    c,=f.commit(f.write("A",19,previous=a.version_sha256))
    head=f.j.head
    f.w.close(f.d,expected_revision=f.w.revision)
    audit=f.j.audit(expected_head=head)
    assert verify_audit(audit,expected_head=head)
    assert not audit.execution_permitted
    assert "target_ids" not in repr(audit)
    assert audit.rows==(a,b,c)
    for altered in (
        replace(audit,rows=(a,b)),
        replace(audit,rows=(a,b,replace(c,value_sha256="b"*64))),
        replace(audit,rows=(replace(a,transaction=2),b,c)),
        replace(audit,transactions=8),
        replace(audit,head="b"*64),
        replace(audit,execution_permitted=True),
    ):
        with pytest.raises(ValueError):verify_audit(altered,expected_head=head)
    with pytest.raises(ValueError):verify_audit(audit,expected_head="c"*64)
