"""Paired source mutation + M publication; same source evidence and operator budget."""
import json
from time import perf_counter
from statistics import median
from ..hkb.bound_world import world,report
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.superposition import Memory
from .owner_update import write,revoke
from .benchmark_local_refresh import compare,total


def panel(seed,n,width):
    w=world(seed,n,reserved=("new",));b=w.body
    refbody=KnowledgeBody.loads(b.dumps())
    m=Memory.acquire(b,("sense",),width=width,seed=seed)
    ref=Memory.acquire(refbody,("sense",),width=width,seed=seed)
    rows=[]
    for label,packet,expected in [
        ("revision-red",report("obs-held-0","red","held-0",w.states["held-2"],1),0),
        ("revision-blue",report("obs-held-0","blue","held-0",w.states["held-2"],1),0),
        ("revoke",None,None),
        ("insert-red",report("added","red","new",w.states["held-1"]),None),
        ("insert-blue",report("added","blue","new",w.states["held-1"]),None),
        ("revision-unchanged",report("obs-held-3","red","held-3",w.states["held-3"],1),0),
    ]:
        def local():
            if packet is None:return revoke(m,_receipt(b._active["obs-held-0.red"][0]))
            return write(m,packet,expected_prior=expected)
        def stock():
            if packet is None:refbody.revoke(_receipt(refbody._active["obs-held-0.red"][0]))
            else:refbody.write(packet,expected_prior=expected)
            return ref.refresh()
        if len(rows)%2:
            t=perf_counter();r=local();dt=perf_counter()-t
            t=perf_counter();fresh=stock();st=perf_counter()-t
        else:
            t=perf_counter();fresh=stock();st=perf_counter()-t
            t=perf_counter();r=local();dt=perf_counter()-t
        old=m;m=r.memory;ref=fresh
        assert b.dumps()==refbody.dumps()
        count,err=compare(m,ref)
        assert sum(p is q for p in old.pages for q in m.pages)==r.reused_pages
        rows.append(dict(label=label,mode=r.mode,local_ms=dt*1000,stock_ms=st*1000,
            dirty_addresses=r.dirty_addresses,local_factual_reads=r.factual_reads,
            stock_factual_reads=sum(k[3]=="sense" for k in refbody._postings),
            kept=r.reused_pages,old_pages=len(old.pages),pages=len(m.pages),max_error=err,
            addresses=count,local_memory_bytes=total(m),stock_memory_bytes=total(ref),
            persistent_extra_dependency_bytes=0))
    return dict(seed=seed,n=n,width=width,updates=rows)


if __name__=="__main__":
    panels=[]
    for seed in (17693,17699,17707):
        for n in (32,96,192):
            for width in (256,512):
                p=panel(seed,n,width);panels.append(p)
                print(seed,n,width,median(r["stock_ms"]/r["local_ms"] for r in p["updates"]),flush=True)
    rows=[r for p in panels for r in p["updates"]]
    report=dict(panels=panels,summary=dict(updates=len(rows),address_comparisons=sum(r["addresses"] for r in rows),
        max_error=max(r["max_error"] for r in rows),median_speedup=median(r["stock_ms"]/r["local_ms"] for r in rows),
        min_speedup=min(r["stock_ms"]/r["local_ms"] for r in rows),
        max_speedup=max(r["stock_ms"]/r["local_ms"] for r in rows),
        median_factual_reduction=median(1-r["local_factual_reads"]/r["stock_factual_reads"] for r in rows),
        median_memory_ratio=median(r["local_memory_bytes"]/r["stock_memory_bytes"] for r in rows),
        compactions=sum(r["mode"]=="compacted" for r in rows)))
    print(json.dumps(report["summary"]),flush=True)
    with open("OWNER_UPDATE_RESULTS.json","w") as f:json.dump(report,f,indent=2,sort_keys=True)
