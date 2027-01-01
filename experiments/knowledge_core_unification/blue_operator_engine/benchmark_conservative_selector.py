"""Fresh disjoint real-native-token source worlds and causal feedback stress.
No physical organism ticks. Hard per-query modeled primitive-term budgets."""
from __future__ import annotations
import argparse,json,lzma,time,itertools
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from .selector import OperatorSelector,Plan
from .conservative_selector import BaselineBackedSelector
from .benchmark_selector import Bank,NAMES,ACTUAL_PLANS
from ..blue_zone_activation.geometry import Geometry,Frame,unit
from ..blue_zone_activation.benchmark import make_core
from ziwago.core.harmonic_microzones import compile_native_tokens

POLICIES=("baseline","static_full","conservative","conservative_sham","linear","linear_sham",*NAMES)
SLOTS=(18,9,4)

def make_rows(core,seed,regime,token_ids):
    rng=np.random.default_rng(seed+491)
    table=compile_native_tokens(core.vsa_encoder,token_ids,dtype=np.float64)
    vectors=unit(table.flat)
    oa,ra,ca=SLOTS
    a=rng.permutation(np.tile(np.arange(3),oa//3));b=rng.permutation(np.tile(np.arange(3),ra//3))
    c=rng.permutation(np.array([0,1,2,0]))
    rows=[]
    for ctx in range(ca):
        pairs=list(itertools.product(range(oa),range(ra)))
        for j,k in enumerate(rng.permutation(len(pairs))):
            i,r=pairs[k]
            y=int((a[i]+b[r]+c[ctx])%3)
            if regime=="conditional":
                y=int((a[i]+c[ctx])%3 if ctx==0 else (b[r]+c[ctx])%3 if ctx==1 else (a[i]*b[r]+c[ctx])%3 if ctx==2 else (a[i]+b[r]+c[ctx])%3)
            # 72 FIT, 30 initial full-info CAL, 30 single feedback CAL, 30 HELD.
            group="fit" if j<72 else "base" if j<102 else "online" if j<132 else "held"
            rows.append(dict(key=(i,r,ctx),stage="A" if ctx<3 else "B",split=group,y=y,
                             roles=np.stack([vectors[i],vectors[oa+r],vectors[oa+ra+ctx]])))
    return rows,dict(seed=seed,regime=regime,token_ids=list(map(int,token_ids)),native_hash=sha256(table.bins.tobytes()).hexdigest())

def run(core,seed,regime,token_ids,feedback_rate,adaptive_probes=False):
    rows,prov=make_rows(core,seed,regime,token_ids)
    geo=Geometry(seed+171)
    frames=[geo.frame(r["roles"],"factorized") for r in rows];pins=[f.digest for f in frames]
    labels=np.array([r["y"] for r in rows]);bank=Bank(seed)
    rng=np.random.default_rng(seed+751)
    chemistry=np.c_[rng.uniform(.4,1.3,len(rows)),rng.uniform(0,.35,len(rows))]
    available_feedback=np.random.default_rng(seed+119).random(len(rows))<feedback_rate
    plans=ACTUAL_PLANS;cost={p.name:p.cost for p in plans}
    def budget(i):return 240. if chemistry[i,0]/(1.+chemistry[i,1])<.70 else 1888.
    def key(i):return rows[i]["key"][2],budget(i)
    def affordable(i):return np.array([p.cost<=budget(i) for p in plans])
    def groups(st,split):return [i for i,r in enumerate(rows) if r["stage"]==st and r["split"]==split]
    baseline_counts={};full_counts={};routes={};full_routes={}
    selectors={m:BaselineBackedSelector(plans,input_dim=64,context_dim=16,seed=seed,capacity=32,adaptive_probes=adaptive_probes)
               for m in ("conservative","conservative_sham")}
    selectors.update({m:OperatorSelector(plans,input_dim=64,context_dim=16,seed=seed,exploration=.65,cost_weight=.02)
                      for m in ("linear","linear_sham")})
    history={m:0. for m in selectors};logs={};prior={};result={}
    def recompute_route(counts,d):
        for k,v in counts.items():
            allow=np.array([p.cost<=k[1] for p in plans])
            d[k]=NAMES[int(np.argmax(np.where(allow,v,-1)))]
    def add_counts(counts,ii):
        for i in ii:
            # Strong static oracle CAL (not HELD) scores every affordable
            # arm. Its compute is greater, explicitly accounted below.
            k=key(i);hits=np.zeros(len(plans),int)
            for j,p in enumerate(plans):
                if p.cost<=budget(i):hits[j]=int(bank.score(frames[i],p.name)[0].argmax()==labels[i])
            counts.setdefault(k,np.zeros(len(plans),int));counts[k]+=hits
            g=("global",budget(i));counts.setdefault(g,np.zeros(len(plans),int));counts[g]+=hits
    def static_route(i,full=False):
        d=full_routes if full else routes;k=key(i)
        return d.get(k,d.get(("global",budget(i)),NAMES[0]))
    def args(i,m,frame):
        atp,ado=chemistry[i]
        return dict(context=frame.h[48:],atp=atp,ado=ado,history=history.get(m,0.),budget=budget(i))
    def choose(i,m,f,explore):
        if m in ("conservative","conservative_sham"):
            q=selectors[m].choose(f.h,baseline=static_route(i),**args(i,m,f),explore=explore,
                                  mode="sham" if m.endswith("sham") else "conservative")
            return q.name,q,q.reason
        if m in ("linear","linear_sham"):
            q=selectors[m].choose(f.h,**args(i,m,f),explore=explore,mode="sham" if m.endswith("sham") else "adaptive")
            return q.name,q,"linear"
        n=static_route(i,m=="static_full") if m in ("baseline","static_full") else m
        if cost[n]>budget(i):n=NAMES[0]
        return n,None,"fixed"
    def eval_rows(idx,m,noise=0.):
        p=[];chosen=[];times=[];ops=[];reason=[];scores=[]
        rng=np.random.default_rng(seed+771)
        for i in idx:
            f=frames[i]
            if noise:f=Frame(unit(f.h+rng.normal(size=64)*noise/8),f.mode)
            t=time.perf_counter_ns()
            n,q,why=choose(i,m,f,False)
            z,terms=bank.score(f,n);dt=time.perf_counter_ns()-t
            assert terms<=cost[n]<=budget(i)
            p.append(int(z.argmax()));chosen.append(n);times.append(dt);ops.append(terms);reason.append(why);scores.append(z.tolist())
        return dict(correct=int(np.sum(labels[idx]==p)),n=len(idx),pred=p,actions=chosen,reason=reason,
                    changed_from_baseline=sum(n!=static_route(i) for i,n in zip(idx,chosen)),
                    median_us=float(np.median(times)/1000),terms=sum(ops),charge=sum(cost[n] for n in chosen),
                    budget=sum(budget(i) for i in idx),scores=scores)
    for st in ("A","B"):
        fi,ba,on,he=(groups(st,s) for s in ("fit","base","online","held"))
        bank.update([frames[i] for i in fi],labels[fi])
        add_counts(baseline_counts,ba);recompute_route(baseline_counts,routes)
        add_counts(full_counts,ba+on);recompute_route(full_counts,full_routes)
        order=np.random.default_rng(seed+771+(st=="B")).permutation(on)
        logs[st]={}
        for m,s in selectors.items():
            rr=[]
            for i0 in order:
                i=int(i0);n,q,why=choose(i,m,frames[i],True);z,terms=bank.score(frames[i],n)
                assert terms<=cost[n]<=budget(i);hit=int(z.argmax()==labels[i])
                got=bool(available_feedback[i])
                if got:
                    s.observe(q,success=hit,realized_cost=terms);history[m]=.9*history[m]+.1*hit
                else:s.abandon(q)
                rr.append(dict(i=i,plan=n,baseline=static_route(i),reason=why,observed=got,hit=hit,terms=terms))
            logs[st][m]=rr
        out={}
        for m in POLICIES:
            old=groups("A","held")
            z=eval_rows(old,m);out[m]={"old":z}
            if st=="A":prior[m]=z["pred"]
            else:
                y=labels[old]
                out[m].update(new=eval_rows(he,m),noise=eval_rows(old+he,m,.2),
                              retained=int(np.sum((y==prior[m])&(y==z["pred"]))),
                              prior_correct=int(np.sum(y==prior[m])))
        out["state"]={m:s.summary() for m,s in selectors.items()}
        out["routes"]={str(k):v for k,v in routes.items()};out["full_routes"]={str(k):v for k,v in full_routes.items()}
        result[st]=out
    assert pins==[f.digest for f in frames]
    return dict(seed=seed,regime=regime,feedback_rate=feedback_rate,provenance=prov,
                input_pins=pins,rows=[{k:v for k,v in r.items() if k!="roles"} for r in rows],
                chemistry=chemistry.tolist(),feedback=logs,results=result,
                adaptive_probes=adaptive_probes,scope="detached, disjoint actual native token IDs across worlds, known roles; no native ticks")

def stress(seed,scenario,feedback_rate,adaptive_probes=False):
    # Observable context [1,0] or [0,1] and hard equal/low budgets; reward law
    # hidden from chooser. Common uniform draw per observation across policies.
    plans=(Plan("a",1),Plan("b",1.5),Plan("c",1.5));names=[p.name for p in plans]
    cand={m:BaselineBackedSelector(plans,input_dim=2,context_dim=2,seed=seed,capacity=8,adaptive_probes=adaptive_probes)
          for m in ("conservative","conservative_sham")}
    cand["linear"]=OperatorSelector(plans,input_dim=2,context_dim=2,seed=seed,exploration=.65,cost_weight=.02)
    history={m:0. for m in cand}
    policies=("baseline",*cand)
    rng=np.random.default_rng(seed)
    feedback=rng.random(480)<feedback_rate
    draw=rng.random(480)
    logs={m:[] for m in policies};checks={}
    def law(c,st):
        if scenario=="static_optimal":return [.92,.20,.10] if c==0 else [.88,.25,.12]
        if st==0:return [.92,.20,.10] if c==0 else [.88,.25,.12]
        return [.92,.20,.10] if c==0 else [.08,.12,.95]
    def pick(m,c,budget,explore):
        x=np.eye(2)[c]
        if m=="baseline":return "a",None,"baseline"
        if m.startswith("conservative"):
            q=cand[m].choose(x,context=x,baseline="a",budget=budget,explore=explore,history=history[m],
                             mode="sham" if m.endswith("sham") else "conservative")
            return q.name,q,q.reason
        q=cand[m].choose(x,context=x,budget=budget,explore=explore,history=history[m])
        return q.name,q,"linear"
    for t in range(480):
        c=t%2;st=int(t>=240);b=1.5 if t%10>=2 else 1.
        p=law(c,st)
        for m in policies:
            n,q,why=pick(m,c,b,True);j=names.index(n);assert plans[j].cost<=b
            hit=int(draw[t]<p[j])
            if q is not None:
                if feedback[t]:
                    cand[m].observe(q,success=hit);history[m]=.9*history[m]+.1*hit
                else:cand[m].abandon(q)
            logs[m].append(dict(t=t,ctx=c,budget=b,plan=n,reason=why,success=hit,observed=bool(feedback[t])))
        if t in (239,299,359,419,479):
            checks[str(t)]={}
            for m in policies:
                rows=[]
                for c0 in (0,1):
                    for budget in (1.,1.5):
                        n,_,why=pick(m,c0,budget,False);j=names.index(n)
                        rows.append(dict(ctx=c0,budget=budget,plan=n,expected_success=law(c0,st)[j],reason=why))
                checks[str(t)][m]=rows
    return dict(seed=seed,scenario=scenario,feedback_rate=feedback_rate,feedback=logs,evaluation=checks,
                state={m:s.summary() for m,s in cand.items()},adaptive_probes=adaptive_probes)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[12401,12409,12413,12421])
    p.add_argument("--adaptive-probes",action="store_true")
    args=p.parse_args()
    # Disjoint from previous source bank IDs and other fresh seed banks.
    # Previous receipts contain exact token IDs; read only our authorized
    # synthetic fixture metadata. Sample once from large canonical ID pool.
    known=set()
    for f in Path(__file__).parent.glob("selector_evidence*.xz"):
        for r in json.loads(lzma.open(f).read()):
            known.update(r["provenance"]["token_ids"])
    allowed=np.array([i for i in range(1000,50000) if i not in known])
    if args.seeds[0]!=12401:
        first=np.random.default_rng(411004).choice(allowed,size=4*sum(SLOTS),replace=False)
        allowed=allowed[~np.isin(allowed,first)]
    rng=np.random.default_rng(411004+int(args.seeds[0]-12401));ids=rng.choice(allowed,size=len(args.seeds)*sum(SLOTS),replace=False).reshape(len(args.seeds),sum(SLOTS))
    result=dict(source=[],stress=[])
    def save():
        args.out.write_bytes(lzma.compress(json.dumps(result,allow_nan=False).encode(),preset=3))
    for k,seed in enumerate(args.seeds):
        core=make_core(seed,args.assets)
        try:
            for regime in ("conditional","additive"):
                for rate in (1.,.25):
                    result["source"].append(run(core,seed,regime,ids[k],rate,args.adaptive_probes));print("source",seed,regime,rate,flush=True)
            save()
        finally:core.close()
    for seed in args.seeds:
        for scenario in ("static_optimal","shift"):
            for rate in (1.,.25):
                result["stress"].append(stress(seed,scenario,rate,args.adaptive_probes));print("stress",seed,scenario,rate,flush=True)
    save()
if __name__=="__main__":main()
