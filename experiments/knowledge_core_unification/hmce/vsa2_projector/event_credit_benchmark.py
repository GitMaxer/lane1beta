"""Constructed source-tagged event worlds, NOT a Flat/native surrogate."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .event_credit import Scope,Tick,Trace,Factorial,ARMS,calibrate,contrast,_independent
from .relational_correction import propose,verify
from .semantic_atlas import _sha

# Same deterministic routes; independent nuisance, response gains and input
# coordinates by group. Two zones, four physical cells each.
def world(seed):
    return Scope(_sha(["constructed",seed]),_sha(["observed factorial protocol",1]),
                 "constructed/same-clock/one-gain", "synthetic",2,4,8)

def cue(a,b,noise=0.):
    x=np.zeros(64);x[:3]=(a,b,noise);return tuple(x)

def trace(scope,group,state,arm,x,kind="good",offset=0,repeat_noise=0.,scale=1.,regime="factorial"):
    # Event timing fixed by construction. Recurrent-only activity has no credit.
    # Correction law differs from factorial law, to stress bounded local
    # transfer and actual measured protection rather than exact identity.
    a,b,c=x[:3]
    if regime=="factorial":
        vals=np.array([1+.1*a+.1*b+.55*a*b, .9-.3*a*b, 1+.09*a, .8+.1*b])
        vals[:2]=1+(vals[:2]-1)*scale
    else:
        vals=np.array([1+1.5*a+.1*b, .7+.7*a-.1*b, 1+b, .9-.5*b])
        if regime=="nonlinear":vals[2]+=100*a*a
        if regime=="locked":vals[:2]=[1+.5*b,.7+.4*b]
    if kind=="reverse":
        vals[:2]=2-vals[:2]
    if repeat_noise:
        vals[0]+=repeat_noise
    ts=[]
    for i in range(1,scope.horizon+1):
        active=(0,1)
        event=2+offset<=i<=5+offset and kind!="eventless"
        route=(0,) if kind=="route" else active
        sources=(0,0,1,1) if event else (-2,)*4
        if kind=="route" and event:sources=(0,0,-2,-2)
        spikes=(3,2) if event else (0,0)
        values=vals*(1+.02*i) if event else np.full(4,.05)
        ts.append(Tick(i,"awake",route,spikes,sources,tuple(values)))
    return Trace(scope,group,state,_sha([group,arm,kind,regime]),arm,x,0,tuple(ts))

def group(scope,idx,seed,kind="good"):
    rng=np.random.default_rng([seed,idx])
    name=f"{seed}/factorial/{idx}"
    state=_sha([scope.runtime,"snapshot",idx])
    amp=float(rng.uniform(.85,1.15))
    obs=[]
    for arm,(a,b) in zip(ARMS,((0,0),(0,1),(1,0),(1,1),(0,0))):
        x=cue(a*amp,b*amp,float(rng.uniform(-.1,.1)) if arm not in ("00","repeat00") else 0.)
        obs.append(trace(scope,name,state,arm,x,
                   kind=("eventless" if kind=="eventless" else "reverse" if kind=="reverse" else
                         "route" if kind=="route" and arm=="11" else "good"),
                   offset=3 if kind=="delay" and arm=="11" else 0,
                   repeat_noise=.5 if kind=="unstable" and arm=="repeat00" else 0.,
                   scale=0. if kind=="additive" else 1.))
    return Factorial(tuple(obs))

def correction_case(scope,gate,idx,seed,kind="linear"):
    rng=np.random.default_rng([seed,idx,991])
    name=f"{seed}/correct/{idx}"
    state=_sha([scope.runtime,"correction snapshot",idx])
    x=np.asarray(cue(0.,0.,float(rng.uniform(-.1,.1))))
    direct=x.copy();direct[0]=rng.uniform(.07,.10)
    if kind=="locked":direct[1]=.08
    r=kind if kind in ("nonlinear","locked") else "linear"
    specs=[("base",x),("direct",direct),("repeat",x)]
    for i in range(2):
        u=np.zeros(64);u[i]=.12
        specs.extend([(f"p{i}+",x+u),(f"p{i}-",x-u)])
    probes=[trace(scope,name,state,arm,tuple(v),regime=r) for arm,v in specs]
    plan,diag=propose(gate,probes)
    if plan is None:return diag
    fresh=[]
    for arm,v in zip(("verify_base","verify_direct","verify_repeat","verify_corrected"),
                     (x,direct,x,plan.corrected)):
        fresh.append(trace(scope,name+"/fresh",state,arm,tuple(v),regime=r,
                           offset=3 if kind=="support_shift" and arm=="verify_corrected" else 0))
    return verify(plan,fresh)

def run(seed):
    scope=world(seed)
    fit=[group(scope,i,seed) for i in range(24)]
    cal=[group(scope,i,seed) for i in range(24,48)]
    gate,report=calibrate(scope,fit,cal)
    held={}
    for j,k in enumerate(("good","eventless","delay","route","unstable","additive","reverse")):
        data=[group(scope,i,seed,k) for i in range(100+48*j,148+48*j)]
        _independent(data,scope,gate.groups,gate.sources)
        out=[gate.evaluate(x) for x in data]
        counts={}
        for item in out:counts[item["status"]]=counts.get(item["status"],0)+1
        held[k]={"groups":len(out),"status":counts,"credit_candidates":sum(x["credits"] is not None for x in out)}
    # Independent negative calibration is a distribution-shift control.
    shift,shift_report=calibrate(scope,fit,[group(scope,i,seed,"reverse") for i in range(900,924)])
    blocked=sum(shift.evaluate(group(scope,i,seed))["credits"] is None for i in range(940,988))
    correction={}
    for j,k in enumerate(("linear","nonlinear","locked","support_shift")):
        out=[correction_case(scope,gate,i,seed,k) for i in range(1000+j*48,1048+j*48)]
        counts={}
        for item in out:counts[item["status"]]=counts.get(item["status"],0)+1
        ratios=[item["actual_ratio"] for item in out if "actual_ratio" in item]
        correction[k]=dict(groups=len(out),status=counts,
                           median_actual_ratio=float(np.median(ratios)) if ratios else None,
                           max_protected_change=max((item.get("protected_change",0.) for item in out),default=0.))
    return dict(seed=seed,fit=report,held=held,shift=shift_report,shift_refusals=blocked,correction=correction)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    o={"scope":"constructed independent groups, not native evidence","seeds":[]}
    for seed in a.seeds:
        r=run(seed);o["seeds"].append(r)
        print(seed,r["fit"],r["held"],r["correction"],"shift_refusals",r["shift_refusals"],flush=True)
    a.out.write_text(json.dumps(o,indent=2,allow_nan=False))

if __name__=="__main__":main()
