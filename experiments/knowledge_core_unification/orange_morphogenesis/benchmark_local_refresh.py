"""Paired CPU benchmark; no native ticks, GPU or energy claim."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from ..hkb.bound_world import world, report, record
from ..hkb.body import _receipt
from ..hkb.superposition import Memory, values
from .local_refresh import Snapshot, refresh


def recover_all(m):
    result={}
    for p in m.pages:
        decoded=p.unbind(m.seed)
        assert decoded is not None
        assert not result.keys() & decoded.keys()
        result.update(decoded)
    return result


def compare(a,b):
    x,y=recover_all(a),recover_all(b)
    assert x.keys()==y.keys()
    err=0.
    for k in x:
        assert x[k].mask==y[k].mask
        av,bv=values(x[k]),values(y[k])
        err=max(err,float(np.max(np.abs(av-bv))))
    assert err<1e-10
    return len(x),err


def total(m):
    a=m.allocation()
    return a["payload"]+a["directory"]+a["generation_and_epoch"]


def panel(seed,n,width):
    w=world(seed,n,reserved=("new",));b=w.body
    ref=Memory.acquire(b,("sense",),width=width,seed=seed)
    t=perf_counter();snap=Snapshot.capture(ref);capture=perf_counter()-t
    updates=[]
    def run(label):
        nonlocal ref,snap
        # Both routes see identical already-published external observations.
        # Alternate timing order to reduce systematic warm-cache bias.
        old=snap.memory
        if len(updates)%2:
            t=perf_counter();r=refresh(snap);local=perf_counter()-t
            t=perf_counter();fresh=ref.refresh();full=perf_counter()-t
        else:
            t=perf_counter();fresh=ref.refresh();full=perf_counter()-t
            t=perf_counter();r=refresh(snap);local=perf_counter()-t
        snap=r.snapshot;ref=fresh
        count,err=compare(snap.memory,ref)
        exact=sum(p is q for p in old.pages for q in snap.memory.pages)
        assert exact==r.reused_pages
        assert snap.memory.content_current()
        updates.append(dict(label=label,mode=r.mode,local_ms=local*1000,
            full_ms=full*1000,dirty_addresses=r.dirty_addresses,
            local_factual_reads=r.factual_reads,full_factual_reads=sum(k[3]=="sense" for k in b._postings),
            reused_pages=r.reused_pages,rebuilt_pages=r.rebuilt_pages,
            old_pages=r.old_pages,new_pages=r.new_pages,addresses=count,max_error=err,
            local_memory_bytes=total(snap.memory),stock_memory_bytes=total(ref),
            source_index_bytes=snap.index_bytes()))
    for g in ("red","blue"):
        b.write(report("obs-held-0",g,"held-0",w.states["held-2"],1),expected_prior=0)
        run("revision-"+g)
    b.revoke(_receipt(b._active["obs-held-0.red"][0]));run("revoke")
    record(b,"added","new",w.states["held-1"]);run("insert")
    # Same-mask matched corroborated mutation, one read generation.
    for g in ("red","blue"):
        b.write(report("obs-held-3",g,"held-3",w.states["held-3"],1),expected_prior=0)
    run("corroborated-refresh")
    return dict(seed=seed,n=n,width=width,index_capture_ms=capture*1000,updates=updates)


if __name__=="__main__":
    panels=[]
    for seed in (17471,17477,17483):
        for n in (32,96,192):
            for width in (256,512):
                p=panel(seed,n,width);panels.append(p)
                print(json.dumps({k:v for k,v in p.items() if k!="updates"} |
                    {"median_speedup":median(x["full_ms"]/x["local_ms"] for x in p["updates"]),
                     "max_error":max(x["max_error"] for x in p["updates"]) }),flush=True)
    rows=[r for p in panels for r in p["updates"]]
    report=dict(panels=panels,summary=dict(updates=len(rows),address_comparisons=sum(r["addresses"] for r in rows),
        max_error=max(r["max_error"] for r in rows),median_speedup=median(r["full_ms"]/r["local_ms"] for r in rows),
        min_speedup=min(r["full_ms"]/r["local_ms"] for r in rows),
        max_speedup=max(r["full_ms"]/r["local_ms"] for r in rows),
        median_factual_reduction=median(1-r["local_factual_reads"]/r["full_factual_reads"] for r in rows),
        median_source_index_ratio=median(r["source_index_bytes"]/r["stock_memory_bytes"] for r in rows),
        compactions=sum(r["mode"]=="compacted" for r in rows)))
    print(json.dumps(report["summary"]),flush=True)
    with open("LOCAL_REFRESH_RESULTS.json","w") as f:json.dump(report,f,indent=2,sort_keys=True)
