#!/usr/bin/env python3
"""Multi-process immutable prefix publication and external-pin restore."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_knowledge_lineage_v589 import (
    call as writer_call,expected_anchors,KEY,OTHER,
)
from tools.probes.native_knowledge_journal_v587 import temporal_reference
from tools.probes.deep_research.native_knowledge_archive import ArchivePin,load_archive
from tools.probes.deep_research.native_knowledge_lineage import KnowledgeLineage,StreamAnchor
from tools.probes.deep_research.native_knowledge_lineage_manifest import (
    ManifestPin,publish_lineage,restore_lineage,_manifest_path,_archive_path,
)

def publisher(cfg):
    chain=KnowledgeLineage(cfg["genesis"]);root=Path(cfg["store"]);root.mkdir()
    pins=[];lat=[]
    for spec in cfg["generations"]:
        a=ArchivePin(**spec["pin"]);h=load_archive(spec["path"],expected_pin=a)
        anchors=tuple(StreamAnchor(**{**r,"key":tuple(r["key"])}) for r in spec["anchors"])
        chain=chain.append(h,anchors=anchors,expected_head=chain.head,expected_pin=a)
        start=time.perf_counter_ns();p=publish_lineage(root,chain,expected_head=chain.head);lat.append((time.perf_counter_ns()-start)/1e6)
        pins.append(asdict(p))
    files=list(root.iterdir());data=[x for x in files if x.name.startswith("archive-")];manifests=[x for x in files if x.name.startswith("lineage-")]
    assert len(data)==len(manifests)==3 and len(files)==6
    # Compare retained exact archive byte copies for all three prefixes,
    # including manifests in both arms. Not a compression or disk RSS claim.
    archive_bytes=sum(p.stat().st_size for p in data);manifest_bytes=sum(p.stat().st_size for p in manifests)
    repeated_archive_bytes=sum(sum(k.archive_pin.byte_count for k in chain.links[:i]) for i in range(1,4))
    return dict(pins=pins,archive_bytes=archive_bytes,manifest_bytes=manifest_bytes,
                actual_total_bytes=archive_bytes+manifest_bytes,
                separate_prefix_copies_bytes=repeated_archive_bytes+manifest_bytes,
                unique_files=len(files),publish_ms=lat,pid=__import__("os").getpid())

def refuse(fn):
    try:fn()
    except (ValueError,OSError):return
    raise AssertionError("invalid pinned lineage accepted")

def reader(cfg):
    root=Path(cfg["store"]);pins=[ManifestPin(**p) for p in cfg["pins"]]
    observed=[];restore_times=[];chains=[]
    for p in pins:
        start=time.perf_counter_ns();c=restore_lineage(root,expected_pin=p);restore_times.append((time.perf_counter_ns()-start)/1e6)
        chains.append(c);assert c.head==p.lineage_head and not hasattr(c,"qualify")
        grid=[]
        for k in (KEY,OTHER):
            for valid in range(13):
                for tx in range(c.transactions+1):
                    r=c.project(k,valid_at=valid,known_at=tx,expected_head=c.head)
                    grid.append((k,valid,tx,r.status,r.versions,r.value_sha256));assert not r.execution_permitted
        observed.append(dict(rows=len(grid),sha=data_sha256(tuple(grid)),transactions=c.transactions))
    # Older prefix is explicit, never a fallback for corrupt newer manifest.
    with tempfile.TemporaryDirectory(prefix="v590-corruption-") as tmp:
        clone=Path(tmp)/"clone";shutil.copytree(root,clone)
        newer=_manifest_path(clone,pins[-1]);raw=newer.read_bytes()
        newer.write_bytes(_manifest_path(clone,pins[0]).read_bytes())
        refuse(lambda:restore_lineage(clone,expected_pin=pins[-1]))
        assert restore_lineage(clone,expected_pin=pins[0])==chains[0]
        newer.write_bytes(raw)
        last_archive=_archive_path(clone,chains[-1].links[-1].archive_pin)
        old=last_archive.read_bytes();last_archive.unlink()
        refuse(lambda:restore_lineage(clone,expected_pin=pins[-1]))
        assert restore_lineage(clone,expected_pin=pins[1])==chains[1]
        last_archive.write_bytes(old[:-1]+bytes([old[-1]^1]))
        refuse(lambda:restore_lineage(clone,expected_pin=pins[-1]))
        last_archive.write_bytes(old)
        assert restore_lineage(clone,expected_pin=pins[-1])==chains[-1]
    return dict(prefixes=observed,restore_ms=restore_times,negative_refusals=3,
                previous_prefixes_exact=True,pid=__import__("os").getpid(),execution_permitted=False)

def call(mode,cfg):
    return json.loads(subprocess.check_output([sys.executable,__file__,"--mode",mode,"--config",json.dumps(cfg,separators=(",",":"))],text=True))

def run(root,seed,cap):
    store=root/f"store-{seed}-{cap}";gen=[];heads={};ref=[];writers=[]
    for g in range(3):
        path=root/f"{seed}-{cap}-g{g}.json"
        w=writer_call(["--writer",str(path),"--seed",str(seed),"--capacity",str(cap),"--generation",str(g)])
        rows=w["records"];gen.append(dict(path=str(path),pin=w["pin"],anchors=expected_anchors(rows,heads)))
        writers.append(dict(pid=w["pid"],ticks=w["ticks"],checks=w["checks"],evictions=w["evictions"]))
        for r in rows:r["key"]=tuple(r["key"]);heads[r["key"],r["source"]]=r["version"];ref.append(r)
    p=call("publisher",dict(store=str(store),genesis=data_sha256(("manifest-fixture",seed,cap)),generations=gen))
    r=call("reader",dict(store=str(store),pins=p["pins"]))
    assert len({w["pid"] for w in writers}|{p["pid"],r["pid"]})==5
    for i,actual in enumerate(r["prefixes"],1):
        expected=[]
        for k in (KEY,OTHER):
            for valid in range(13):
                for tx in range(i*12+1):
                    active,status,value=temporal_reference(ref[:i*12],k,valid,tx)
                    expected.append((k,valid,tx,status,tuple(x["version"] for x in active),value))
        assert data_sha256(tuple(expected))==actual["sha"] and len(expected)==actual["rows"]
    return dict(seed=seed,capacity=cap,writers=writers,publisher=p,reader=r)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path);p.add_argument("--mode",choices=("publisher","reader"));p.add_argument("--config")
    a=p.parse_args();torch.set_num_threads(1)
    if a.mode:print(json.dumps((publisher if a.mode=="publisher" else reader)(json.loads(a.config))));return
    with tempfile.TemporaryDirectory(prefix="v590-manifest-") as tmp:
        panels=[]
        for seed in (5901,5903,5907):
            for cap in (8,32):
                r=run(Path(tmp),seed,cap);panels.append(r)
                print("Verified",seed,cap,r["publisher"]["actual_total_bytes"],r["publisher"]["separate_prefix_copies_bytes"],flush=True)
    a.out.write_text(json.dumps(dict(base="ab7e2638c4acab26f15c5e673c735076e22f1299",panels=panels,release_permitted=False),indent=2)+"\n")
if __name__=="__main__":main()
