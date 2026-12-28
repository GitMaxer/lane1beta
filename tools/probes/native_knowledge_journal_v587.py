#!/usr/bin/env python3
"""Matched synthetic revision stream through actual native hippocampal stores.

Source claims and teacher token IDs are controlled fixture data, not real world
knowledge. Actual physical hippocampal ticks, DHT writes/evictions, language
owner receipts and exact querying, no free-generation or training claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import statistics
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import Claim, NativeKnowledgeJournal, verify_audit
from tools.probes.native_dht_version_window_v586 import oracle as native_scalar

KEYS = (("instrument-A","setting","lab"),("instrument-B","setting","lab"))
SOURCES = ("lab-A","lab-B","lab-C")


def temporal_reference(records,key,t,tx):
    """Independent ascending transaction interpreter, not journal code."""
    slots={}
    for r in records[:tx]:
        if (r["key"]==key and r["start"]<=t
                and (r["end"] is None or t<r["end"])):
            slots[r["source"]]=r
    picked=tuple(slots[s] for s in sorted(slots))
    vals={r["token"] for r in picked if r["operation"]=="assert"}
    status=("unknown" if not picked else "withdrawn" if not vals else
            "agreement" if len(vals)==1 else "conflict")
    value=data_sha256((next(iter(vals)),)) if status=="agreement" else None
    return picked,status,value


def latest_global_control(records,key,t,tx):
    # Incorrect when separate source streams disagree. This control is not
    # a real model or a benchmark result, just the naive metadata rule.
    rows=[r for r in records[:tx] if r["key"]==key and r["start"]<=t
          and (r["end"] is None or t<r["end"])]
    if not rows:return "unknown",None
    r=rows[-1]
    return ("withdrawn",None) if r["operation"]=="retract" else ("agreement",data_sha256((r["token"],)))


def fail(fn):
    try:fn()
    except ValueError:return
    raise AssertionError("invalid operation accepted")


@torch.no_grad()
def run(capacity,seed):
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=seed).episodic
    d=h.vsa_dht;d.shard_capacity=capacity
    w=VersionedExactDHT(d,scope=data_sha256(("v587",capacity,seed)),quiescent=True)
    j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
    rng=random.Random(seed)
    generator=torch.Generator().manual_seed(seed)
    # Shared key inputs + source-specific perturbations, no value-specific
    # input or target used by query. Source metadata is caller evidence.
    prototypes={k:torch.rand(1,32,generator=generator) for k in KEYS}
    heads={};cues={};records=[];live_counts=Counter();history_counts=Counter()
    commit_ns=[];query_ns=[];evictions=refusals=observed=0
    history_mismatches=naive_disagreements=0
    snapshots_checked=0
    for i in range(40):
        if i < 14:
            key=KEYS[i%2]
            source,op,token,start,end=(
                ("lab-A","assert",17,0,None),
                ("lab-B","assert",18,0,None),
                ("lab-A","assert",18,0,None),
                ("lab-B","retract",91,0,None),
                ("lab-A","retract",92,0,None),
                ("lab-A","assert",19,0,None),
                ("lab-A","assert",20,4,8),
            )[i//2]
        else:
            key=rng.choice(KEYS)
            source=rng.choice(SOURCES)
            start=rng.randrange(8)
            end=None if rng.random()<.45 else start+rng.randrange(1,6)
            op="retract" if heads.get((key,source)) and rng.random()<.27 else "assert"
            token=rng.randrange(17,21)
        prior=heads.get((key,source))
        eid=d.next_ep_id
        literal=(key,source,start,end,op,token,i)
        source_sha=data_sha256(literal)
        x=(prototypes[key]+.15*torch.rand(1,32,generator=generator)).clamp(0,1)
        u=h.step(x,ach=.7,adenosine=.1,learn=False)
        old=w.revision;previous_ids=set(d.episodes_vsa)
        assert h.store_episode(u.ec,u.dg,u.ca3,.3+(i%7)*.07,.2,context=h._context_ema,
            language_payload={"query":u.ca3.flatten(),"target_ids":[token],"key":f"source-{i}"},
            chronology={"source_sha256":source_sha,"trajectory_id":source,
                        "step":0,"tick":i+1,"previous_tick":None})
        ids=set(d.episodes_vsa)
        removed=tuple(sorted(previous_ids-ids));evictions+=len(removed)
        q=d.episode_slot_codes[eid]
        fail(lambda:w.query(d,q,expected_revision=old));refusals+=1
        rev=w.refresh(d,expected_revision=old,added=tuple(sorted(ids-previous_ids)),removed=removed)
        cues.setdefault(key,q)
        rr=w.query(d,q,expected_revision=rev,top_k=capacity)
        assert rr.hits==native_scalar(d,q,capacity);observed+=1
        claim=Claim(key,source,start,end,op,prior,eid,source_sha)
        before=data_sha256(export_runtime_tree(h));rstate=torch.get_rng_state().clone()
        t0=time.perf_counter_ns()
        row,=j.commit(((claim,q,rr),),expected_head=j.head,expected_revision=rev)
        commit_ns.append(time.perf_counter_ns()-t0)
        heads[key,source]=row.version_sha256
        records.append(dict(key=key,source=source,start=start,end=end,operation=op,token=token,
                            eid=eid,version=row.version_sha256,source_sha256=source_sha,
                            prior=prior,transaction=i+1,dht_revision=rev,journal_head=j.head,
                            evidence_sha256=rr.receipt_sha256,evicted=removed))
        assert data_sha256(export_runtime_tree(h))==before and torch.equal(torch.get_rng_state(),rstate);snapshots_checked+=1
        # Probe both full and narrow exact recall against original cue,
        # not against the known target of the current logical revision.
        for k in KEYS:
            if k not in cues:continue
            for top in (3,capacity):
                query=cues[k];receipt=w.query(d,query,expected_revision=rev,top_k=top)
                assert receipt.hits==native_scalar(d,query,top);observed+=1
                for valid_at in (0,4,8):
                    active,ps,pv=temporal_reference(records,k,valid_at,len(records))
                    bound={r["eid"] for r in active}
                    live_payload={e[5]["dht_episode_id"] for e in h.episodes
                                  if len(e)>5 and isinstance(e[5],dict) and "dht_episode_id" in e[5]}
                    required={r["eid"] for r in active if r["operation"]=="assert"}
                    hit_ids=tuple(z[0] for z in receipt.hits)
                    status=("binding_unavailable" if not bound <= (ids & live_payload) else
                            "eligible_agreement" if ps=="agreement" and required <= set(hit_ids) else
                            "not_recalled" if ps=="agreement" else ps)
                    expected_ids=tuple(e for e in hit_ids if e in required) if status=="eligible_agreement" else ()
                    t0=time.perf_counter_ns()
                    report=j.qualify(k,query,receipt,valid_at=valid_at,expected_head=j.head,expected_revision=rev)
                    query_ns.append(time.perf_counter_ns()-t0)
                    assert (report.projection.status,report.projection.value_sha256)==(ps,pv)
                    assert report.status==status and report.eligible_ids==expected_ids
                    assert report.projection.versions==tuple(r["version"] for r in active)
                    assert not report.execution_permitted and j.validate_eligibility(query,receipt,report)
                    live_counts[status]+=1
        assert data_sha256(export_runtime_tree(h))==before and torch.equal(torch.get_rng_state(),rstate);snapshots_checked+=1
    # Exhaustive historical grid; evictions are independent of metadata.
    for key in KEYS:
        for t in range(14):
            for tx in range(41):
                active,status,value=temporal_reference(records,key,t,tx)
                p=j.project(key,valid_at=t,known_at=tx,expected_head=j.head)
                history_mismatches+=int((p.status,p.value_sha256,p.versions)!=(status,value,tuple(r["version"] for r in active)))
                history_counts[status]+=1
                naive_disagreements+=int(latest_global_control(records,key,t,tx)!=(status,value))
    assert history_mismatches==0
    pin=j.head
    audit=j.audit(expected_head=pin)
    assert verify_audit(audit,expected_head=pin)
    return dict(capacity=capacity,seed=seed,ticks=40,actual_native_writes=40,evictions=evictions,
                compared_exact_native_queries=observed,stale_native_refusals=refusals,
                snapshots_and_rng_unchanged=snapshots_checked,live=live_counts,
                history=history_counts,history_mismatches=history_mismatches,
                global_latest_control_disagreements=naive_disagreements,
                commit_median_ms=statistics.median(commit_ns)/1e6,
                qualify_median_ms=statistics.median(query_ns)/1e6,records=records,
                audit_verified=True, audit=asdict(audit),
                execution_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    results=[]
    for seed in (5871,5873,5877):
        for cap in (16,64):
            r=run(cap,seed);results.append(r)
            print("verified",seed,cap,"live",dict(r["live"]),"history",sum(r["history"].values()),flush=True)
    a.out.write_text(json.dumps(dict(base="8520ac54245c2c875f3b9635bd083af303426b50",
                                    data="controlled synthetic revision metadata; actual native physical stores",
                                    runs=results,release_permitted=False),indent=2)+"\n")

if __name__=="__main__":main()
