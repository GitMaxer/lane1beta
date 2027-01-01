"""Matched source-catalogue comparison and lifecycle stress across mixed tiles."""
import json,time
from collections import Counter
import numpy as np
from .tiered import Ledger,Memory
from ..purple_tt_consolidation_20270101.carrier import equivalent
from ..hkb.superposition import Slot,_build,values
from ..hkb.lattice import Field

SHAPE=(4,5,6,4)
MODES=("constant","triadic","entropy","mixed")
SEEDS=(262101,262103,262107,262109)
def fixture(seed):
    rng=np.random.default_rng(seed)
    a=rng.integers(1,7,4);b=rng.integers(1,7,5);c=rng.integers(1,7,6)
    records={}; heldout={}
    for t,mode in enumerate(MODES):
        for i,j,k in np.ndindex(SHAPE[:-1]):
            if mode=="constant":v=(.25,.25,.5,17/63)
            elif mode=="triadic" or (mode=="mixed" and i<2):
                q=int(a[i])*int(b[j])*int(c[k])/1000
                v=(.2+q,.3-q/2,.5-q/2,17/63)
            else:
                v=(*rng.dirichlet(np.ones(3)),int(rng.integers(64))/63)
            (heldout if i==3 else records)[t,i,j,k]=tuple(map(float,v))
    return records,heldout
def observed_ledger(records):
    return Ledger.create("source-test").observe([(k,g,0,v) for k,v in records.items() for g in ("direct-a","direct-b")])
def score(m,l,expected,heldout):
    start=time.perf_counter()
    answers=m.read_many(tuple(expected)+tuple(heldout),l)
    elapsed=(time.perf_counter()-start)*1e3
    return {"correct":sum(s=="observed" and equivalent(v,t)
                          for (s,v),t in zip(answers[:len(expected)],expected.values(),strict=True)),
            "unknown_refused":sum(s=="unknown" for s,v in answers[len(expected):]),"unknown_total":len(heldout),
            "read_ms":elapsed}
def footprint(m):
    sizes=Counter()
    for _,t in m.tiles:sizes.update(t.sizes())
    return dict(sizes)
def hkb_control(l,records,width,seed):
    resolved=l.resolved()
    result={}
    total_bytes=0; correct=0; build_ms=0;read_ms=0;cap_admitted=0
    for tile in range(len(MODES)):
        rows=[(k,v) for k,v in records.items() if k[0]==tile]
        items=[]; truth={}
        for k,v in rows:
            _,i,j,o=k
            addr=(f"tile-{tile}",f"context-{i}",0,f"pred-{j}","source",f"object-{o}","target")
            truth[addr]=v
            items.append((Slot(addr,1,resolved[k][1]),Field(((0,round(v[3]*63),tuple(v[:3])),))))
        start=time.perf_counter();pages=_build(items,width,seed,{})
        build_ms+=(time.perf_counter()-start)*1e3
        start=time.perf_counter()
        recovered={}
        for page in pages:recovered.update(page.unbind(seed))
        read_ms+=(time.perf_counter()-start)*1e3
        payload=sum(len(p.signal) for p in pages);total_bytes+=payload
        correct+=sum(equivalent(values(f).tolist(),truth[k]) for k,f in recovered.items())
        cap_admitted+=payload<=120*32
    return {"payload":total_bytes,"correct":correct,"stock_build_ms":build_ms,"stock_page_batch_ms":read_ms,
            "tiles_fit_same_cap":cap_admitted}
def run(seed):
    rec,held=fixture(seed); l=observed_ledger(rec)
    out={"seed":seed,"n":len(rec),"heldout":len(held),"strategies":{}}
    for strategy in ("flat","tt","cp","adaptive","bounded"):
        start=time.perf_counter();m=Memory.build(l,SHAPE,record_cap=120,overlay_cap=4,strategy=strategy)
        build=(time.perf_counter()-start)*1e3
        out["strategies"][strategy]={"build_ms":build,"size":footprint(m),
            "codecs":{n:t.codec.kind for n,t in m.tiles},**score(m,l,rec,held)}
        if strategy=="bounded": chosen=m
    out["hkb_256"]=hkb_control(l,rec,256,seed)
    out["hkb_512"]=hkb_control(l,rec,512,seed)
    # Corrections and new context acquired from distinct receipts: process
    # one change per epoch, crossing the fast overlay threshold. Old owner facts protected.
    m=chosen; authority=l; current=dict(rec); history=[]
    protected=set(rec)
    changed=next(k for k in rec if k[0]==1)
    correction=(.5,.1,.4,10/63)
    def step(events,actual,expected_compaction=None):
        nonlocal m,authority
        before=dict(m.tiles); start=time.perf_counter()
        new=authority.observe(events)
        assert m.read_many([changed],new)[0][0]=="stale"
        newmem,comp=m.refresh(new)
        duration=(time.perf_counter()-start)*1000
        # Compare all existing independently attested unaffected values.
        old_keys=tuple(sorted(protected & actual.keys()))
        answers=newmem.read_many(old_keys,new)
        assert all(s=="observed" and equivalent(v,actual[k]) for k,(s,v) in zip(old_keys,answers,strict=True))
        keep=tuple(i for i,t in newmem.tiles if i in before and t is before[i])
        history.append({"epoch":new.epoch,"protected":len(old_keys),"compacted":list(comp),
                        "unchanged_tile_identity":list(keep),"refresh_ms":duration,
                        "overlay_entries":{i:len(t.overlay) for i,t in newmem.tiles}})
        if expected_compaction is not None:assert comp==expected_compaction
        m,authority=newmem,new
    protected.remove(changed);current.pop(changed)
    step([(changed,"direct-a",1,correction)],current)
    assert m.read_many([changed],authority)[0][0]=="uncertain"
    current[changed]=correction
    step([(changed,"direct-b",1,correction)],current)
    assert equivalent(m.read_many([changed],authority)[0][1],correction)
    rev=next(k for k in rec if k[0]==1 and k!=changed)
    protected.remove(rev);current.pop(rev)
    step([(rev,"direct-a",1,None)],current)
    assert m.read_many([rev],authority)[0][0]=="uncertain"
    step([(rev,"direct-b",1,None)],current)
    assert m.read_many([rev],authority)[0][0]=="revoked"
    new_keys=tuple(k for k in held if k[0]==1)[:5]
    for k in new_keys:
        current[k]=held[k]
        step([(k,g,0,held[k]) for g in ("direct-a","direct-b")],current)
        assert m.read_many([k],authority)[0][0]=="observed"
    out["lifecycle"]=history;out["post"]=score(m,authority,current,{k:v for k,v in held.items() if k not in new_keys})
    out["post"]["revocation_status"]=m.read_many([rev],authority)[0][0]
    out["post"]["codecs"]={n:t.codec.kind for n,t in m.tiles}
    return out
if __name__=="__main__":
    print(json.dumps([run(s) for s in SEEDS],indent=2,default=lambda x:x.item()))
