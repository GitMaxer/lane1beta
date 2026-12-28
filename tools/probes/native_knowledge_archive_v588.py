#!/usr/bin/env python3
"""Independent process V588 archive writer/reader with controlled fresh sources.

The synthetic source fixture is independently recreated in each process.
Actual native hippocampal ticks/stores and resident DHT/replay evidence, not
native free generation. Reader receives only external archive pin, path and
seed/capacity; it does not receive writer's native state, values or oracle.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import Claim,NativeKnowledgeJournal,JournalAudit,JournalRow
from tools.probes.deep_research.versioned_routes import NativeVersionBinding
from tools.probes.deep_research.native_knowledge_archive import (
    ArchivePin,encode_archive,decode_archive,load_archive,publish_archive,compare_fresh_observations,
    validate_reobservation,
)
from tools.probes.native_knowledge_journal_v587 import temporal_reference

KEY=("instrument","calibration","lab")
OTHER=("instrument2","setting","lab")
SEEDS=(5881,5883,5887)
VALID_AT=5


def fixture(seed):
    # Source content includes operation/interval and value; no native output.
    raw=[
        (KEY,"A",0,None,"assert",17),
        (KEY,"B",0,None,"assert",18),
        (KEY,"A",0,None,"assert",18),
        (KEY,"C",0,None,"assert",18),
        (KEY,"C",0,None,"retract",91),
        (KEY,"B",4,8,"assert",19),
        (KEY,"B",4,8,"assert",18),
        (KEY,"A",10,12,"retract",92),
    ]
    rng=random.Random(seed)
    for i in range(32):
        s=rng.choice(("D","E","F"));a=rng.randrange(10);b=a+rng.randrange(1,6) if rng.random()<.5 else None
        raw.append((OTHER,s,a,b,"assert",rng.randrange(20,25)))
    rows=[]
    for i,(k,s,a,b,op,val) in enumerate(raw):
        sha=data_sha256(("controlled-external-source-v588",seed,i,k,s,a,b,op,val))
        rows.append(dict(key=k,source=s,start=a,end=b,operation=op,token=val,
                         source_sha256=sha,observed_tick=i+1))
    return rows


class Native:
    def __init__(self,cap,seed):
        self.h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=seed).episodic
        self.d=self.h.vsa_dht;self.d.shard_capacity=cap
        self.w=VersionedExactDHT(self.d,scope=data_sha256(("archive-v588",cap,seed)),quiescent=True)
        self.j=NativeKnowledgeJournal(self.h,self.w,expected_revision=self.w.revision,quiescent=True)
        self.generator=torch.Generator().manual_seed(seed)
        self.input={k:torch.rand(1,32,generator=self.generator) for k in (KEY,OTHER)}
        self.heads={};self.ticks=0;self.evictions=0;self.checked=0
        self.cap=cap

    def observe(self,r,*,fresh=False,reuse=False,token_override=None):
        # A distinct physical step on the native owner. The external source
        # fixture's chronology is a caller attestation, not native clock proof.
        self.ticks+=1
        x=(self.input[r["key"]]+.04*torch.rand(1,32,generator=self.generator)).clamp(0,1)
        u=self.h.step(x,ach=.7,adenosine=.1,learn=False)
        old=self.w.revision;ids=set(self.d.episodes_vsa);eid=self.d.next_ep_id
        step=int(fresh and not reuse);tick=r["observed_tick"]+step
        assert self.h.store_episode(u.ec,u.dg,u.ca3,.4,.2,context=self.h._context_ema,
            language_payload={"query":u.ca3.flatten(),"target_ids":[r["token"] if token_override is None else token_override],
                              "key":f"source-{eid}"},
            chronology={"source_sha256":r["source_sha256"],"trajectory_id":r["source"],
                        "step":step,"tick":tick,"previous_tick":r["observed_tick"] if step else None})
        now=set(self.d.episodes_vsa);removed=tuple(sorted(ids-now));self.evictions+=len(removed)
        self.w.refresh(self.d,expected_revision=old,added=tuple(sorted(now-ids)),removed=removed)
        c=Claim(r["key"],r["source"],r["start"],r["end"],r["operation"],
                self.heads.get((r["key"],r["source"])),eid,r["source_sha256"])
        q=self.d.episode_slot_codes[eid];receipt=self.w.query(self.d,q,expected_revision=self.w.revision,top_k=self.cap)
        before=data_sha256(export_runtime_tree(self.h));rng=torch.get_rng_state().clone()
        row,=self.j.commit(((c,q,receipt),),expected_head=self.j.head,expected_revision=self.w.revision)
        self.heads[c.key,c.source]=row.version_sha256
        assert data_sha256(export_runtime_tree(self.h))==before and torch.equal(rng,torch.get_rng_state())
        self.checked+=1
        return row

    def qualify(self,eid):
        q=self.d.episode_slot_codes[eid]
        r=self.w.query(self.d,q,expected_revision=self.w.revision,top_k=self.cap)
        v=self.j.qualify(KEY,q,r,valid_at=VALID_AT,expected_head=self.j.head,expected_revision=self.w.revision)
        return q,r,v


def grid(records):
    rows=[]
    for key in (KEY,OTHER):
        for valid in range(15):
            for tx in range(41):
                active,status,value=temporal_reference(records,key,valid,tx)
                rows.append((key,valid,tx,status,tuple(r["version"] for r in active),value))
    return tuple(rows)


def writer(path,cap,seed):
    n=Native(cap,seed);rows=[]
    for r in fixture(seed):
        o=n.observe(r)
        rows.append(dict(r,version=o.version_sha256,eid=o.claim.native_episode_id))
    # Verify a current history can outlive DHT evidence. Explicitly remove
    # any still resident original primary evidence (not replay payload).
    removed=[]
    for o in n.j.rows[:8]:
        eid=o.claim.native_episode_id
        if eid in n.d.episodes_vsa:
            prior=n.w.revision;n.d._evict_episode(eid)
            n.w.refresh(n.d,expected_revision=prior,added=(),removed=(eid,));removed.append(eid)
    assert not set(range(8)) & set(n.d.episodes_vsa)
    expected=grid(rows)
    for key,valid,tx,status,versions,value in expected:
        p=n.j.project(key,valid_at=valid,known_at=tx,expected_head=n.j.head)
        assert (p.status,p.versions,p.value_sha256)==(status,versions,value)
    audit=n.j.audit(expected_head=n.j.head)
    start=time.perf_counter_ns()
    pin=publish_archive(path,audit,expected_head=n.j.head)
    elapsed=time.perf_counter_ns()-start
    # Writer retains no live window after publication.
    n.w.close(n.d,expected_revision=n.w.revision)
    assert n.j.audit(expected_head=pin.journal_head)==audit
    return dict(pin=asdict(pin),archive_bytes=pin.byte_count,
                pretty_json_bytes=len(json.dumps({"schema":"lane.knowledge.archive.v1","audit":asdict(audit)},indent=2,ensure_ascii=False).encode()),
                writer_ticks=n.ticks,writer_writes=n.ticks,automatic_evictions=n.evictions,
                explicit_dht_retractions=len(removed),writer_state_rng_checks=n.checked,
                independent_grid_count=len(expected),independent_grid_sha256=data_sha256(expected),
                publish_ms=elapsed/1e6,writer_pid=__import__("os").getpid())


def fail(fn):
    try:fn()
    except (ValueError,OSError):return
    raise AssertionError("invalid archive/receipt operation accepted")


def reader(path,cap,seed,pin):
    start=time.perf_counter_ns();h=load_archive(path,expected_pin=pin);load_ms=(time.perf_counter_ns()-start)/1e6
    rs=[]
    for key in (KEY,OTHER):
        for valid in range(15):
            for tx in range(41):
                p=h.project(key,valid_at=valid,known_at=tx,expected_pin=pin)
                assert not p.execution_permitted
                rs.append((key,valid,tx,p.status,p.versions,p.value_sha256))
    raw=Path(path).read_bytes()
    altered=raw[:len(raw)//2]+bytes([raw[len(raw)//2]^1])+raw[len(raw)//2+1:]
    fail(lambda:decode_archive(altered,expected_pin=pin))
    fail(lambda:decode_archive(raw[:-1],expected_pin=pin))
    fail(lambda:decode_archive(raw+b" ",expected_pin=pin))
    fail(lambda:decode_archive(raw,expected_pin=ArchivePin(pin.sha256,"a"*64,pin.byte_count)))
    assert not hasattr(h,"qualify")
    source=fixture(seed)
    # Re-observe the independently reconstructed source records, rather
    # than decoding values from metadata hashes. Include prior C assertion
    # so new C withdrawal has its own new predecessor in the fresh journal.
    tests={};ticks=0;checks=0
    for mode in ("matching","reused_chronology","changed_value","missing_source"):
        n=Native(cap,seed+100)
        chosen=(2,3,4,6) if mode!="missing_source" else (2,3,4)
        for i in chosen:
            o=n.observe(source[i],fresh=True,reuse=mode=="reused_chronology",
                        token_override=19 if mode=="changed_value" and i==2 else None)
        q,r,v=n.qualify(o.claim.native_episode_id)
        before=data_sha256(export_runtime_tree(n.h));rng=torch.get_rng_state().clone()
        report=compare_fresh_observations(h,n.j,q,r,v,expected_pin=pin)
        expected={"matching":"matching_fresh_observations",
                  "reused_chronology":"reused_or_contested_chronology",
                  "changed_value":"live_not_eligible",
                  "missing_source":"source_set_or_content_changed"}[mode]
        assert report.status==expected,(mode,report.status,v.status)
        assert not report.execution_permitted and not hasattr(report,"eligible_ids")
        assert validate_reobservation(h,n.j,q,r,v,report,expected_pin=pin)
        assert data_sha256(export_runtime_tree(n.h))==before and torch.equal(rng,torch.get_rng_state())
        n.checked+=1
        # Actual new physical episode invalidates the previously scoped receipt.
        n.observe(source[8],fresh=True)
        fail(lambda:validate_reobservation(h,n.j,q,r,v,report,expected_pin=pin))
        ticks+=n.ticks;checks+=n.checked
        tests[mode]=dict(status=report.status,live_status=v.status,matching_versions=report.matching_versions,
                         receipt_sha256=report.receipt_sha256,stale_reobservation_refused=True)
    return dict(reader_pid=__import__("os").getpid(),read_ms=load_ms,
                restored_grid_count=len(rs),restored_grid_sha256=data_sha256(tuple(rs)),
                corrupt_or_wrong_pin_refusals=4,fresh_or_negative_native_ticks=ticks,
                fresh_state_rng_checks=checks,comparison_controls=tests,
                execution_permitted=False)


def child(mode,path,cap,seed,pin=None):
    cmd=[sys.executable,__file__,"--mode",mode,"--path",str(path),"--cap",str(cap),"--seed",str(seed)]
    if pin is not None:cmd+=["--pin",json.dumps(pin,separators=(",",":"))]
    return json.loads(subprocess.check_output(cmd,text=True))


def format_scale(count):
    """Data-only limit stress, intentionally artificial binding digests.

    No native evidence, no live use or claim of actual source qualification.
    The independently held fixture head tests the format/chain, not truth.
    """
    genesis=data_sha256(("format-scale-only",count));head=genesis
    heads={};rows=[];reference=[]
    for i in range(count):
        tx=i+1;k=("synthetic-"+str(i%8),"test","scope")
        source="source-"+str((i//8)%4)
        sha=data_sha256(("synthetic-source",i))
        receipt=data_sha256(("synthetic-receipt",i))
        c=Claim(k,source,i%13, i%13+3 if i%5==0 else None,"assert",heads.get((k,source)),i,sha)
        v=data_sha256(("lane.claim.v1",head,tx,asdict(c),receipt))
        b=NativeVersionBinding(v,i,data_sha256(("synthetic-owner",i)),sha,source,0,tx)
        row=JournalRow(c,tx,v,b,data_sha256((17+i%3,)),receipt,None)
        head=data_sha256(("lane.journal.commit.v1",head,tx,(asdict(row),)))
        heads[k,source]=v;rows.append(row)
        reference.append(dict(key=k,source=source,start=c.valid_from,end=c.valid_to,operation="assert",token=17+i%3,version=v))
    audit=JournalAudit(genesis,head,count,tuple(rows))
    t=time.perf_counter_ns();raw,pin=encode_archive(audit,expected_head=head);encode_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();h=decode_archive(raw,expected_pin=pin);decode_ms=(time.perf_counter_ns()-t)/1e6
    assert h.audit==audit
    tested=0;t=time.perf_counter_ns()
    for i in range(64):
        key=("synthetic-"+str(i%8),"test","scope");valid=i%15;tx=(i*97)%(count+1)
        active,status,value=temporal_reference(reference,key,valid,tx)
        p=h.project(key,valid_at=valid,known_at=tx,expected_pin=pin)
        assert (p.status,p.versions,p.value_sha256)==(status,tuple(x["version"] for x in active),value)
        tested+=1
    elapsed=(time.perf_counter_ns()-t)/1e6
    pretty=len(json.dumps({"schema":"lane.knowledge.archive.v1","audit":asdict(audit)},indent=2,ensure_ascii=False).encode())
    return dict(rows=count,bytes=len(raw),pretty_json_bytes=pretty,encode_ms=encode_ms,decode_ms=decode_ms,
                historical_checks=tested,paired_reference_and_lookup_ms=elapsed,
                exact_restoration=True,native_evidence=False,execution_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path)
    p.add_argument("--mode",choices=("writer","reader"));p.add_argument("--path",type=Path)
    p.add_argument("--cap",type=int);p.add_argument("--seed",type=int);p.add_argument("--pin")
    a=p.parse_args();torch.set_num_threads(1)
    if a.mode=="writer":print(json.dumps(writer(a.path,a.cap,a.seed)));return
    if a.mode=="reader":print(json.dumps(reader(a.path,a.cap,a.seed,ArchivePin(**json.loads(a.pin)))));return
    out=[]
    with tempfile.TemporaryDirectory(prefix="v588-archive-") as tmp:
        for seed in SEEDS:
            for cap in (16,64):
                path=Path(tmp)/f"{seed}-{cap}.json"
                w=child("writer",path,cap,seed)
                r=child("reader",path,cap,seed,w["pin"])
                assert w["writer_pid"]!=r["reader_pid"]
                assert w["independent_grid_count"]==r["restored_grid_count"] and w["independent_grid_sha256"]==r["restored_grid_sha256"]
                out.append(dict(seed=seed,capacity=cap,writer=w,reader=r))
                print("Verified",seed,cap,w["archive_bytes"],r["restored_grid_count"],flush=True)
    scales=[format_scale(c) for c in (128,1024,4096)]
    for s in scales:print("Format only",s["rows"],s["bytes"],flush=True)
    a.out.write_text(json.dumps(dict(base="63bb679badd5f09ce0f5ccdd5a468594bfb190fa",panels=out,format_stress=scales,
                                    release_permitted=False),indent=2)+"\n")

if __name__=="__main__":main()
