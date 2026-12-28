#!/usr/bin/env python3
"""Independent native sessions; data-only global lineage projection."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_knowledge_archive_v588 import Native,KEY,OTHER
from tools.probes.native_knowledge_journal_v587 import temporal_reference
from tools.probes.deep_research.native_knowledge_archive import ArchivePin,publish_archive,load_archive
from tools.probes.deep_research.native_knowledge_lineage import KnowledgeLineage,StreamAnchor

def docs(seed):
    def row(i,key,source,begin,end,op,val,fresh=False):
        sha=data_sha256(("source-fixture-v589",seed,i,key,source,begin,end,op,val))
        return dict(key=key,source=source,start=begin,end=end,operation=op,token=val,
                    source_sha256=sha,observed_tick=i+1,fresh=fresh)
    a=row(0,KEY,"A",0,None,"assert",17)
    b=row(1,KEY,"B",0,None,"assert",18)
    c=row(13,KEY,"C",0,None,"assert",18)
    session=[
        [a,b],
        [row(12,KEY,"A",4,8,"assert",18),c,dict(b,fresh=True),row(15,KEY,"B",6,None,"retract",91)],
        [row(24,KEY,"A",4,8,"assert",19),dict(c,fresh=True),row(26,KEY,"C",0,None,"retract",91),
         row(27,KEY,"B",9,None,"assert",19)],
    ]
    rng=random.Random(seed)
    for gen,rows in enumerate(session):
        for i in range(len(rows),12):
            start=rng.randrange(10);end=start+2 if i%2 else None
            rows.append(row(gen*12+i,OTHER,"bg-"+str(i%3),start,end,"assert",rng.randrange(20,25)))
    return session

def writer(path,seed,cap,generation):
    native=Native(cap,seed+generation)
    records=[]
    for doc in docs(seed)[generation]:
        r=native.observe(doc,fresh=doc["fresh"])
        records.append(dict(doc,version=r.version_sha256,local_tx=r.transaction,eid=r.claim.native_episode_id))
    # Preserve only data-only audit; actual source evidence can be evicted.
    audit=native.j.audit(expected_head=native.j.head)
    pin=publish_archive(path,audit,expected_head=audit.head)
    native.w.close(native.d,expected_revision=native.w.revision)
    return dict(records=records,pin=asdict(pin),pid=__import__("os").getpid(),
                ticks=native.ticks,evictions=native.evictions,checks=native.checked)

def expected_anchors(rows,heads):
    first={}
    for r in rows:
        k=(tuple(r["key"]),r["source"]);first.setdefault(k,r["version"])
    return [dict(key=k,source=s,first_local_version=v,previous_global_version=heads.get((k,s)))
            for (k,s),v in sorted(first.items())]

def refusal(fn):
    try:fn()
    except ValueError:return
    raise AssertionError("invalid generation accepted")

def reader(config):
    lineage=KnowledgeLineage(config["genesis"]);histories=[];refused=0;counts=[]
    for spec in config["generations"]:
        pin=ArchivePin(**spec["pin"]);h=load_archive(spec["path"],expected_pin=pin)
        anchors=tuple(StreamAnchor(**{**a,"key":tuple(a["key"])}) for a in spec["anchors"])
        if lineage.links:
            wrong=tuple(StreamAnchor(a.key,a.source,a.first_local_version,None) for a in anchors)
            refusal(lambda:lineage.append(h,anchors=wrong,expected_head=lineage.head,expected_pin=pin));refused+=1
            refusal(lambda:lineage.append(h,anchors=anchors,expected_head=lineage.genesis,expected_pin=pin));refused+=1
        lineage=lineage.append(h,anchors=anchors,expected_head=lineage.head,expected_pin=pin)
        histories.append(h)
        counts.append([lineage.row_count,lineage.transactions])
        refusal(lambda:lineage.append(h,anchors=lineage.required_anchors(h,expected_head=lineage.head),
                                      expected_head=lineage.head,expected_pin=pin));refused+=1
    assert not hasattr(lineage,"qualify")
    observed=[];statuses={}
    t0=time.perf_counter_ns()
    for k in (KEY,OTHER):
        for valid in range(13):
            for tx in range(37):
                p=lineage.project(k,valid_at=valid,known_at=tx,expected_head=lineage.head)
                assert p.execution_permitted is False
                observed.append((k,valid,tx,p.status,p.versions,p.value_sha256));statuses[p.status]=statuses.get(p.status,0)+1
    return dict(head=lineage.head,links=[asdict(x) for x in lineage.links],counts=counts,
                grid_count=len(observed),grid_sha=data_sha256(tuple(observed)),status_counts=statuses,
                projection_ms=(time.perf_counter_ns()-t0)/1e6,refusals=refused,pid=__import__("os").getpid(),
                execution_permitted=False)

def call(args):
    return json.loads(subprocess.check_output([sys.executable,__file__,*args],text=True))

def run(root,seed,cap):
    writes=[];heads={};generations=[];ref=[]
    for g in range(3):
        path=root/f"{seed}-{cap}-{g}.json"
        w=call(["--writer",str(path),"--seed",str(seed),"--capacity",str(cap),"--generation",str(g)])
        writes.append(w);rows=w["records"]
        generations.append(dict(path=str(path),pin=w["pin"],anchors=expected_anchors(rows,heads)))
        for r in rows:
            r["key"]=tuple(r["key"])
            heads[r["key"],r["source"]]=r["version"];ref.append(r)
    cfg=dict(genesis=data_sha256(("lineage-fixture",seed,cap)),generations=generations)
    actual=call(["--reader",json.dumps(cfg,separators=(",",":"))])
    expected=[]
    for k in (KEY,OTHER):
        for valid in range(13):
            for tx in range(37):
                active,status,value=temporal_reference(ref,k,valid,tx)
                expected.append((k,valid,tx,status,tuple(r["version"] for r in active),value))
    assert data_sha256(tuple(expected))==actual["grid_sha"] and actual["grid_count"]==len(expected)
    assert len({w["pid"] for w in writes}|{actual["pid"]})==4
    return dict(seed=seed,capacity=cap,writers=writes,reader=actual,reference_sha=data_sha256(tuple(expected)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path)
    p.add_argument("--writer",type=Path);p.add_argument("--reader")
    p.add_argument("--seed",type=int);p.add_argument("--capacity",type=int);p.add_argument("--generation",type=int)
    a=p.parse_args();torch.set_num_threads(1)
    if a.writer:print(json.dumps(writer(a.writer,a.seed,a.capacity,a.generation)));return
    if a.reader:print(json.dumps(reader(json.loads(a.reader))));return
    with tempfile.TemporaryDirectory(prefix="v589-lineage-") as tmp:
        panels=[]
        for seed in (5891,5893,5897):
            for cap in (8,32):
                r=run(Path(tmp),seed,cap);panels.append(r)
                print("Verified",seed,cap,r["reader"]["grid_count"],flush=True)
    a.out.write_text(json.dumps(dict(base="298a2784310e0da0442e31590f6b548d2f5f6db6",panels=panels,
                                    release_permitted=False),indent=2)+"\n")
if __name__=="__main__":main()
