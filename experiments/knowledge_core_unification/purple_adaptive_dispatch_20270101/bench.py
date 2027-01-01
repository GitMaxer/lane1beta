"""Prespecified calibration followed by fresh, varying-size churn tests."""
import json,time,statistics
from math import ceil
import numpy as np
from .bulk import transact as bulk
from .dispatch import Policy
from ..purple_delta_source_20270101.source import Source
from ..purple_delta_source_20270101.memory import Pair,Memory
from ..purple_delta_source_20270101.persistent import leaves
from ..purple_delta_source_20270101.bench import retained_size
from ..purple_tt_consolidation_20270101.carrier import equivalent

SHAPE=(2,4,8,4)
CAL=((265101,32,False),(265103,96,True),(265107,200,False))
VAL=((265211,32,False),(265213,32,True),(265217,96,False),(265219,96,True),
     (265223,200,False),(265229,200,True))
THRESHOLDS=(0.,.01,.02,.05,.1,.2,.35,.5,.75,1.01)

def fixture(seed,n,uneven):
    rng=np.random.default_rng(seed)
    rec={};unknown={}
    for t in range(n):
        a,b,c=rng.integers(1,7,2),rng.integers(1,7,4),rng.integers(1,7,8)
        cap=32 if uneven and t%2==0 else 64 if uneven else 48
        for ordinal,(i,j,k) in enumerate(np.ndindex(SHAPE[:-1])):
            kind=t%4
            if kind==0:v=(.25,.25,.5,20/63)
            elif kind==1 or (kind==3 and i==0):
                p=int(a[i])*int(b[j])*int(c[k])/1000
                v=(.2+p,.3-p/2,.5-p/2,17/63)
            else:v=(*rng.dirichlet(np.ones(3)),int(rng.integers(64))/63)
            (rec if ordinal<cap else unknown)[t,i,j,k]=tuple(map(float,v))
    initial=[(k,g,0,v) for k,v in rec.items() for g in ("shared","local-"+str(k[0]))]
    src=Source.create("dispatch-test",depth=max(1,(n-1).bit_length()),shard_cap=64)
    src,_=src.observe(initial,src.head)
    return Pair(src,Memory.build(src,SHAPE,record_cap=64,overlay_cap=4,strategy="tt")),rec,unknown

def calls(pair,events,group,policy=None,order=("delta","bulk","dispatch")):
    out={};metrics={};duration={}
    for route in order:
        if route=="dispatch" and policy is None:continue
        start=time.perf_counter()
        if route=="delta":
            r,m=(pair.revoke_group(group,pair.source.head) if group is not None
                 else pair.transact(events,pair.source.head))
        elif route=="bulk":r,m=bulk(pair,events,pair.source.head,group=group)
        else:r,m=policy.transact(pair,events,pair.source.head,group=group)
        elapsed=(time.perf_counter()-start)*1000
        out[route]=r;metrics[route]=m;duration[route]=elapsed
    assert len({r.source.head for r in out.values()})==1
    assert len({r.memory.seal for r in out.values()})==1
    return out,metrics,duration

def event_list(pair,tiles,selector,step):
    events=[]
    for t in tiles:
        rows=pair.source.tile(t).rows
        keys=sorted({r.key for r in rows if r.value is not None})
        key=keys[selector%len(keys)]
        value=(.3,.25,.45,(10+step)%64/63)
        for r in rows:
            if r.key==key:events.append((key,r.group,r.revision+1,value))
    return events

def read_check(pair,keys,expected):
    start=time.perf_counter()
    actual=pair.memory.read_many(keys,pair.source)
    read_ms=(time.perf_counter()-start)*1000
    known=refused=0
    for k,(st,v) in zip(keys,actual,strict=True):
        truth=expected.get(k,("unknown",None))
        assert st==truth[0],(k,st,truth)
        if st=="observed":
            assert equivalent(v,truth[1]);known+=1
        else:refused+=1
    return dict(correct=known,refused=refused,read_ms=read_ms)

def calibration():
    raw=[]
    for seed,n,uneven in CAL:
        pair,facts,unknown=fixture(seed,n,uneven)
        rng=np.random.default_rng(seed+1)
        scenarios=[]
        for frac in (1/n,.125,.5,1):
            tiles=tuple(map(int,rng.choice(n,size=max(1,ceil(n*frac)),replace=False)))
            scenarios.append((event_list(pair,tiles,0,1),None,len(tiles)/n))
        scenarios.extend([(None,"local-0",1/n),(None,"shared",1.)])
        for j,(events,group,frac) in enumerate(scenarios):
            order=("delta","bulk") if (seed+j)%2 else ("bulk","delta")
            out,metrics,duration=calls(pair,events,group,order=order)
            raw.append(dict(seed=seed,n=n,uneven=uneven,scenario="revoke" if group else "write",group=group,
                            fraction=frac,ms=duration,source_head=out["bulk"].source.head))
    # Minimize equally-weighted normalized regret on calibration only.
    scores={}
    for threshold in THRESHOLDS:
        scores[str(threshold)]=sum((x["ms"]["bulk" if x["fraction"]>=threshold else "delta"]/min(x["ms"].values())) for x in raw)/len(raw)
    best=min(THRESHOLDS,key=lambda t:(scores[str(t)],t))
    return Policy(best,tuple(seed for seed,n,uneven in CAL)),dict(calibration=raw,scores=scores,threshold=best)

def validation(seed,n,uneven,policy):
    pair,facts,unknown=fixture(seed,n,uneven)
    initial_bytes=retained_size(pair)
    expected={k:("observed",v) for k,v in facts.items()}
    keys=tuple(facts)+tuple(unknown)
    history=[];protected=0
    initial=read_check(pair,keys,expected)
    rng=np.random.default_rng(seed+2)
    # six distinct local edits to cross overlay threshold, then acquire novel.
    group=None
    for step in range(12):
        if step<6:
            events=event_list(pair,(1,),step,step)
        elif step==6:
            k=next(k for k in unknown if k[0]==0)
            events=[(k,g,0,unknown[k]) for g in ("shared","local-0")]
        elif step in (7,8,9):
            count=ceil(n*(.125,.5,1)[step-7])
            tiles=tuple(map(int,rng.choice(n,size=count,replace=False)))
            events=event_list(pair,tiles,step+1,step)
        elif step==10:events=None;group="local-3"
        else:events=None;group="shared"
        if group is None:
            targets={k:v for k,g,r,v in events}
            for k,v in targets.items():expected[k]=("observed",v)
        else:
            targets={}
            for t in pair.source.group_tiles(group):
                sh=pair.source.tile(t)
                for r in sh.rows:
                    if r.group==group and r.value is not None:
                        # Initial fixture has exactly two source groups.
                        prior=expected.get(r.key,("unknown",None))[0]
                        targets[r.key]=None
                        expected[r.key]=("uncertain" if prior=="observed" else "revoked",None)
        unaffected={k for k,(st,v) in expected.items() if st=="observed" and k not in targets}
        protected+=len(unaffected)
        permutation=[("delta","bulk","dispatch"),("bulk","dispatch","delta"),("dispatch","delta","bulk")]
        out,metrics,duration=calls(pair,events,group,policy,permutation[step%3])
        # Exact source and M seal already checked; compare every read to independent expected truth.
        checks={route:read_check(r,keys,expected) for route,r in out.items()}
        for i in range(n):
            if i not in out["dispatch"].source.touched:
                assert pair.memory.tile(i) is out["dispatch"].memory.tile(i)
        history.append(dict(step=step,group=group,fraction=metrics["dispatch"]["touched_fraction"],
                            choice=metrics["dispatch"]["route"],source_head=out["dispatch"].source.head,
                            ms=duration,metrics=metrics,reads=checks,protected=len(unaffected)))
        pair=out["dispatch"]
    return dict(seed=seed,tiles=n,uneven=uneven,known=len(facts),unknown=len(unknown),initial_bytes=initial_bytes,
                final_bytes=retained_size(pair),initial_read=initial,protected_checks=protected,events=history,
                final_source=pair.source.stats(),final_memory=pair.memory.stats())

if __name__=="__main__":
    policy,data=calibration()
    data["validation"]=[validation(seed,n,uneven,policy) for seed,n,uneven in VAL]
    print(json.dumps(data,indent=2,default=lambda v:v.item()))
