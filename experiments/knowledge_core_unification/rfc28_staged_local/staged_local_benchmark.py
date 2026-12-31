"""Exact RFC27 archive + synthetic held-out replay of prospective staged local
certificate. Fixed thresholds and split before measuring held query response.
No native execution, no learned role target, no change to organism.
"""
import json,hashlib,time,resource
from pathlib import Path
import numpy as np
from staged_local_certificate import measure_case,tests,require
from transport import (DEV,HOLD,CORNERS,DOSE,ThresholdTape,effect,action_rows,P,D,exact_repeat)
from experiment27 import SCHEMA,SCOPE

MODES=(("amplitude",False),("direction",False),("amplitude",True),("direction",True))
def run_arms(U,prior,actual,scope,budget,held,val):
    rows={}
    for mode,stage in MODES:
        t=time.perf_counter_ns()
        a=measure_case(U,prior,actual,scope,mode,budget,held,val,stage)
        a["elapsed_ms"]=(time.perf_counter_ns()-t)/1e6
        require(a["budget"]==budget,"equal actual acquisition count")
        rows[mode+("_staged"if stage else "_fit_only")]=a
    return rows

def summary(rows):
    out={}
    for family in dict.fromkeys(r["family"]for r in rows):
        rr=[r for r in rows if r["family"]==family];d={}
        for m in rr[0]["arms"]:
            arms=[r["arms"][m]for r in rr];q=[v for a in arms for v in a["results"]]
            d[m]=dict(worlds=len(arms),query_count=len(q),fit_and_validation=sum(a["budget"]for a in arms),
                raw_good=sum(v["actual_good"]for v in q),median_relative=float(np.median([v["relative"]for v in q])),
                geometry_accept=sum(v["geometry"]for v in q),geometry_false=sum(v["geometry"]and not v["actual_good"]for v in q),
                certificate_accept=sum(v["accepted"]for v in q),certificate_good=sum(v["accepted"]and v["actual_good"]for v in q),
                certificate_false=sum(v["accepted"]and not v["actual_good"]for v in q),
                validator_total=sum(len(a["checks"])for a in arms),validators_pass=sum(v["qualified"]for a in arms for v in a["checks"]),
                median_run_ms=float(np.median([a["elapsed_ms"]for a in arms])))
        out[family]=d
    return out

def synthetic():
    rows=[]
    # Fresh independent worlds. Geometry and splits never condition on outcomes.
    for seed in (28301,28307,28319,28343):
        rng=np.random.default_rng(seed)
        centers=np.array([[1.,0,0,0],[-1.,0,0,0],[0,1.,0,0],[0,-1.,0,0]])
        U=np.vstack([c+rng.normal(0,.12,(12,4))for c in centers]);U/=np.linalg.norm(U,axis=1,keepdims=True)
        partitions=[rng.permutation(np.arange(i*12,(i+1)*12))for i in range(4)]
        held=tuple(int(j)for x in partitions for j in x[:3]);val=tuple(int(j)for x in partitions for j in x[3:5])
        W=rng.normal(0,.05,(4,64));direction=rng.normal(size=4);direction/=np.linalg.norm(direction)
        spike=rng.normal(0,.07,64)
        for family in ("synthetic_smooth","synthetic_threshold"):
            law=lambda w,t:U@w if family.endswith("smooth") else U@w+((U@direction)>t)[:,None]*spike
            # 3 previously measured contexts, all equally available to every arm.
            prior=np.concatenate([law(W+rng.normal(0,.003,W.shape),t)for t in (-.15,0.,.15)],axis=1)
            actual=law(W,.05)
            rows.append(dict(family=family,seed=seed,prior_probe_cost=3*len(U),current_action_budget=24,
                held=held,validation=val,arms=run_arms(U,prior,actual,str(seed)+family,24,held,val)))
    return rows

def actual_archive(path):
    raw=path.read_text();h=hashlib.sha256(raw.encode()).hexdigest()
    require(h=="a8121987d7123a63b3a6553ce3f0335f7728ecf0da8549bc0ef513b75bd126dd","exact archive")
    prefix=json.dumps(dict(schema=SCHEMA,scope=SCOPE),separators=(",",":"))[:-1]+',"owners":['
    require(raw.startswith(prefix),"schema");pos=len(prefix);dec=json.JSONDecoder();rows=[]
    actions=[(k,a)for k,a in action_rows().items()if abs(np.sum(a*a)-DOSE)<=1e-14]
    U=np.stack([a[P-1,:D]for k,a in actions])/np.sqrt(DOSE);require(len(U)==8,"equal dose")
    for j,seed in enumerate(DEV+HOLD):
        x,pos=dec.raw_decode(raw,pos);require(x["seed"]==seed,"source owner")
        Y={}
        for c in CORNERS:
            A=x["arms"][c];z=ThresholdTape.decode(A["off"])
            require(exact_repeat(z,ThresholdTape.decode(A["off_repeat"])),"OFF repeat")
            ts=[ThresholdTape.decode(A[k])for k,a in actions]
            require(all(abs(t.trace.cost-DOSE)<=1e-14 and np.array_equal(t.trace.action,a)for t,(k,a)in zip(ts,actions)),"exact action shell")
            Y[c]=np.stack([effect(z.trace,t.trace)for t in ts])
        for i,c in enumerate(CORNERS):
            # Two fixed held action indices and two validation indices, determined
            # solely from declared seed/state index before any response is used.
            split=np.random.default_rng(seed*101+i).permutation(8)
            held=tuple(map(int,split[:2]));val=tuple(map(int,split[2:4]))
            prior=np.concatenate([Y[s]for s in CORNERS if s!=c],axis=1)
            rows.append(dict(family="archive_hold"if seed in HOLD else "archive_dev",seed=seed,state=c,
                prior_probe_cost=24,current_action_budget=4,held=held,validation=val,
                arms=run_arms(U,prior,Y[c],str(seed)+c,4,held,val)))
        del x
        if j+1<len(DEV+HOLD):require(raw[pos]==",","separator");pos+=1
    require(raw[pos:]==']}','terminal')
    return rows

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--raw",type=Path,required=True,help="verified original RFC27 raw JSON archive");args=parser.parse_args()
    n=tests();rows=synthetic()+actual_archive(args.raw)
    print(json.dumps(dict(scope="detached empirical admission; fixed prospective gate; no runtime/semantic or mathematical error guarantee",
        archive_sha="a8121987d7123a63b3a6553ce3f0335f7728ecf0da8549bc0ef513b75bd126dd",
        tests=n,summary=summary(rows),rows=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True))
