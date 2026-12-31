"""Full factual reader vs compiled path from current distributed memory.
All fixtures held, same packets, same frozen program. Plan costs reported.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME,PATHS,record
from ..hkb.contract import Query,LABELS
from ..hkb.superposition import address
from .coupled_world import calibration,held,truth
from .coupled import freeze,read as reference
from .memory import TangentMemory
from .plan import PagePlan
from .compiled import PathPlan,VerifiedPage,read

SEEDS=(9701,9703,9709)
def key(packet):return address(Query.parse(packet))
def panel(seed,width):
    b,maps,_=calibration(seed);theta=freeze(b,HOME,("a","b"));b,states,queries=held(seed,32)
    memory=TangentMemory.acquire(b,("sense",),width=width,seed=seed)
    t=time.perf_counter_ns()
    full=tuple(PagePlan.compile(memory,p) for p in memory.pages)
    full_build=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    plans=tuple(PagePlan.compile(memory,p,lean=True) for p in memory.pages)
    lean_build=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    certs=tuple(VerifiedPage.certify(memory,p,c) for p,c in zip(memory.pages,plans,strict=True))
    cert_ms=(time.perf_counter_ns()-t)/1e6
    lookup={s.key:(s.mask,i) for i,p in enumerate(memory.pages) for s in p.slots}
    masks=set(m for m,i in lookup.values())
    t=time.perf_counter_ns()
    paths={(m,p):PathPlan.compile(theta,p,m) for m in masks for p in PATHS}
    path_ms=(time.perf_counter_ns()-t)/1e6
    errors=[];plain_times=[];comp_times=[];before={}
    for who,q in queries.items():
        mask,i=lookup[key(q)]
        for path in PATHS:
            t=time.perf_counter_ns();r=reference(memory,theta,q,path);plain_times.append((time.perf_counter_ns()-t)/1e6)
            t=time.perf_counter_ns();s=read(memory,theta,q,paths[mask,path],plans[i],certs[i]);comp_times.append((time.perf_counter_ns()-t)/1e6)
            assert r[:2]==s[:2] and s[0]=="inferred"
            rr,ss=dict(r[2]),dict(s[2]);assert set(rr)==set(ss)
            errors.append(max(float(np.max(np.abs(np.asarray(rr[k])-ss[k]))) for k in rr))
            if path==PATHS[0]:before[who]=ss
    # Update same layout: old value-bound cert is rejected; operator/dual remain.
    who="held-0";q=queries[who];mask,i=lookup[key(q)]
    state={j:tuple(np.roll(v,1)) for j,v in states[who].items()}
    record(b,"obs-"+who,who,state,1);prior=memory;memory=memory.refresh()
    assert read(memory,theta,q,paths[mask,PATHS[0]],plans[i],certs[i])[0]=="stale_certificate"
    t=time.perf_counter_ns();certs2=tuple(VerifiedPage.certify(memory,p,c) for p,c in zip(memory.pages,plans,strict=True));recert_ms=(time.perf_counter_ns()-t)/1e6
    s=read(memory,theta,q,paths[mask,PATHS[0]],plans[i],certs2[i])
    expected=truth(state,maps,PATHS[0]);e=max(float(np.max(np.abs(np.asarray(dict(s[2])[LABELS[j]])-v))) for j,v in expected.items())
    protected=0
    for other,pkt in queries.items():
        if other==who:continue
        mk,idx=lookup[key(pkt)]
        x=read(memory,theta,pkt,paths[mk,PATHS[0]],plans[idx],certs2[idx]);assert x[0]=="inferred"
        protected+=int(max(np.max(np.abs(np.asarray(bef)-dict(x[2])[k])) for k,bef in before[other].items())<1e-10)
    stats=lambda xs:{"median_ms":float(np.median(xs)),"p95_ms":float(np.quantile(xs,.95))}
    return dict(seed=seed,width=width,queries=len(errors),exact=sum(e<1e-10 for e in errors),max_error=max(errors),
                plain=stats(plain_times),compiled=stats(comp_times),full_plan_bytes=sum(c.nbytes() for c in full),
                lean_plan_bytes=sum(c.nbytes() for c in plans),path_bytes=sum(p.nbytes() for p in paths.values()),
                full_plan_compile_ms=full_build,lean_plan_compile_ms=lean_build,certificate_ms=cert_ms,path_compile_ms=path_ms,
                recertificate_ms=recert_ms,changed_error=e,protected=protected,protected_total=len(queries)-1,
                changed_memory=memory.generation!=prior.generation,theta_unchanged=True,old_certificate_rejected=True)
def main(path):
    out=[]
    for seed in SEEDS:
        for width in (256,512):
            d=panel(seed,width);out.append(d);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
            print(seed,width,d["exact"],d["plain"],d["compiled"],flush=True)
if __name__=="__main__":main(sys.argv[1])
