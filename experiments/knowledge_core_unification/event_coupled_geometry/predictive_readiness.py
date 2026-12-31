"""RFC24-S1: prospectively frozen predictive *physical* readiness.
Train only on RFC24 FIT matched fixed-phase observations. No semantic authority.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from geometry import (FIT,CONTEXTS,T,WINDOW,AMP,N,EPS,ROLES,Program,Trace,group,need,pin,rms,
                      match,ready_count,ispin,fp)
from native_geometry import NativePlant

SEEDS=(2489,2503,2521,2531)
THRESHOLDS=(-1.,-.50,-.25,0.,.25,.50)
DIRECTIONS=tuple((a,s) for a in range(4) for s in (-1,1))
RIDGE=2.


def features(t,axis,sign,refr,energy):
    r=np.asarray(refr);e=np.asarray(energy);ii=group(axis)
    need(r.shape==e.shape==(N,) and np.isfinite(r).all() and np.isfinite(e).all(),"feature state")
    # r==2 at t>0 is a receipt of last-tick spiking for configured refractory=2;
    # at t=0 the state was deliberately staggered, so never interpret it as a spike.
    lag=int(t>0)
    return np.array([1.,*[float(t==v) for v in range(WINDOW)],
                     *[float(axis==v) for v in range(4)],float(sign),
                     ready_count(r,e,axis)/16.,float(np.mean((r<=0)&(e>=.72))),
                     float(np.mean(r[ii]==1)),float(np.mean(r==1)),
                     lag*float(np.mean(r[ii]==2)),lag*float(np.mean(r==2)),
                     float(np.mean(e[ii])),float(np.mean(e)),
                     sign*ready_count(r,e,axis)/16.],dtype=float)


def utility(effect):
    return float(np.log1p(effect/.001))


def train(rows):
    # Offline option-value label: utility now minus best later phase, from
    # matched physical trials. Runtime sees ONLY current pre-step features.
    rr=[]
    for case in grouped(rows).values():
        u=[utility(r["effect"]) for r in case]
        rr.extend((r["x"],u[t]-max(u[t+1:])) for t,r in enumerate(case[:-1]))
    x=np.array([r[0] for r in rr]);y=np.array([r[1] for r in rr])
    mu=x.mean(0);sd=x.std(0);mu[0]=0.;sd[0]=1.
    sd=np.where(sd<1e-8,1.,sd)
    v=(x-mu)/sd;reg=np.eye(v.shape[1])*RIDGE;reg[0,0]=.01
    w=np.linalg.solve(v.T@v+reg,v.T@y)
    return {"mu":mu.round(12).tolist(),"sd":sd.round(12).tolist(),"w":w.round(12).tolist()}


def score_now(params,x):
    return float(((np.asarray(x)-params["mu"])/params["sd"])@np.asarray(params["w"]))


def select(params,threshold,rows):
    for t,r in enumerate(rows):
        if score_now(params,r["x"])>=threshold or t==WINDOW-1:
            return t
    raise AssertionError("bounded fallback")


def extract_fit(report):
    need(set(report["tape"]["fit"])=={str(s) for s in FIT},"source FIT inventory")
    records=[]
    for seed in FIT:
        for c in CONTEXTS:
            x=report["tape"]["fit"][str(seed)][c];z=Trace.decode(x["off"])
            need(z.owner==seed and z.context==c,"source owner")
            for axis,sign in DIRECTIONS:
                for t in range(WINDOW):
                    f=Program("F",axis,sign,t+1);a=Trace.decode(x["arms"][f.key]);match(z,a,f)
                    # Label is future physical displacement from the separately
                    # executed phase intervention; it is never an online input.
                    effect=rms(a.layer("mesh")[:-2]-z.layer("mesh")[:-2])
                    records.append({"seed":seed,"context":c,"axis":axis,"sign":sign,"t":t,
                       "x":features(t,axis,sign,z.pre_refr[t],z.pre_energy[t]).tolist(),
                       "y":int(effect>EPS),"effect":effect})
    return records


def grouped(rows):
    g={}
    for r in rows:g.setdefault((r["seed"],r["context"],r["axis"],r["sign"]),[]).append(r)
    for k,v in g.items():
        v.sort(key=lambda r:r["t"]);need([r["t"] for r in v]==list(range(WINDOW)),"phase inventory")
    return g


def fixed_best(rows):
    g=grouped(rows);out={}
    for a,s in DIRECTIONS:
        cases=[v for k,v in g.items() if k[2:]==(a,s)]
        out[f"{a}:{s}"]=1+min(range(WINDOW),key=lambda t:(-sum(utility(v[t]["effect"]) for v in cases),
                                          -sum(v[t]["y"] for v in cases),t))
    return out


def fit_model(report,source_sha):
    need(ispin(source_sha),"source raw SHA")
    rows=extract_fit(report)
    # Threshold chosen by leave-one-FIT-owner-out, not by inspecting RFC24 CAL/HOLD.
    cv={str(h):[] for h in THRESHOLDS}; fixed=[]
    for owner in FIT:
        tr=[r for r in rows if r["seed"]!=owner]
        p=train(tr); fixed_rules=fixed_best(tr)
        for k,rr in grouped([r for r in rows if r["seed"]==owner]).items():
            for h in THRESHOLDS:
                t=select(p,h,rr);cv[str(h)].append([rr[t]["y"],rr[t]["effect"],t+1])
            t=fixed_rules[f"{k[2]}:{k[3]}"]-1
            fixed.append([rr[t]["y"],rr[t]["effect"],t+1])
    score=lambda v:(sum(utility(r[1]) for r in v),sum(r[0] for r in v),-sum(r[2] for r in v))
    th=max(THRESHOLDS,key=lambda h:(score(cv[str(h)]),-h))
    model={"schema":"rfc24-s1-native-receptivity-v1","source_raw_sha256":source_sha,
           "source_report_pin":report["sha256"],"fit_rows_sha256":pin(rows),"fit_owners":list(FIT),
           "fit_observations":len(rows),"threshold":th,"params":train(rows),"fixed":fixed_best(rows),
           "cv":{"event":{k:{"responses":int(sum(vv[0] for vv in v)),"mean_effect":float(np.mean([vv[1] for vv in v])),"mean_utility":float(np.mean([utility(vv[1]) for vv in v]))} for k,v in cv.items()},
                 "fixed":{"responses":int(sum(v[0] for v in fixed)),"mean_effect":float(np.mean([v[1] for v in fixed])),"mean_utility":float(np.mean([utility(v[1]) for v in fixed]))},
                 "cases":len(fixed)},"runtime_authority":False}
    model["sha256"]=pin(model)
    return model


def validate(model):
    need(model["sha256"]==pin({k:v for k,v in model.items() if k!="sha256"}) and
         model["schema"]=="rfc24-s1-native-receptivity-v1" and model["fit_owners"]==list(FIT) and
         model["fit_observations"]==256 and model["threshold"] in THRESHOLDS and
         not model["runtime_authority"],"model freeze")
    need(set(model["fixed"])=={f"{a}:{s}" for a,s in DIRECTIONS} and all(
        type(t) is int and 1<=t<=WINDOW for t in model["fixed"].values()),"fixed phase inventory")
    n=len(features(0,0,1,np.zeros(N),np.ones(N)))
    for k in ("mu","sd","w"):
        v=np.asarray(model["params"][k]);need(v.shape==(n,) and np.isfinite(v).all(),"model parameter shape")
    need(np.min(model["params"]["sd"])>0,"positive feature scale")


@dataclass(frozen=True)
class PredictiveProgram:
    axis:int
    sign:int
    model:dict

    def direction(self):return Program("F",self.axis,self.sign,1).direction()

    def decision(self,t,fired,refr,energy):
        if fired or t>=WINDOW:return False
        return bool(score_now(self.model["params"],features(t,self.axis,self.sign,refr,energy))>=self.model["threshold"] or t==WINDOW-1)

    def schedule(self,pre_refr,pre_energy):
        d=np.zeros((T,8));fired=False
        for t in range(T):
            if self.decision(t,fired,pre_refr[t],pre_energy[t]):
                d[t]=AMP*self.direction();fired=True
        return d


def assess(tape,model):
    validate(model)
    need(set(tape)=={str(s) for s in SEEDS},"fresh owner set")
    anchors=set();base_hashes={c:set() for c in CONTEXTS};rows=[];arms=0
    for seed in SEEDS:
        rr=tape[str(seed)];need(set(rr)==set(CONTEXTS),"s1 context inventory")
        for c,x in rr.items():
            z=Trace.decode(x["off"]);q=Trace.decode(x["repeat"])
            need(z.owner==seed and z.context==c,"fresh owner label");match(z,z,None);match(z,q,None)
            if c==CONTEXTS[0]:
                need(z.anchor not in anchors,"independent anchor");anchors.add(z.anchor)
            else:need(z.anchor==rr["c0"]["off"]["anchor"],"context anchor")
            base_hashes[c].add(fp(z.layer("mesh")))
            need(set(x["cases"])=={f"{a}:{s}" for a,s in DIRECTIONS},"direction inventory");arms+=2
            for axis,sign in DIRECTIONS:
                r=x["cases"][f"{axis}:{sign}"]
                need(set(r)==set(("f1","f2","f3","f4","e6","e10","learned")),"arm inventory")
                ts={k:Trace.decode(v) for k,v in r.items()};arms+=len(ts)
                pp=PredictiveProgram(axis,sign,model)
                for k,v in ts.items():
                    rule=pp if k=="learned" else Program("F" if k[0]=="f" else "E",axis,sign,int(k[1:]))
                    match(z,v,rule)
                # Same causal program/schedule must equal its matched phase arm in
                # every observed layer and end pin (not only Mesh).
                for k in ("learned","e6","e10"):
                    v=ts[k]
                    if v.fire_tick is not None:
                        f=ts[f"f{v.fire_tick}"]
                        need(v.end==f.end and all(np.array_equal(v.layer(n),f.layer(n)) for n,_ in v.layers),
                             "event/fixed realized schedule equivalence")
                fixed_key=f"f{model['fixed'][f'{axis}:{sign}']}"
                mm={}
                for k,v in ts.items():
                    effect=rms(v.layer("mesh")[:-2]-z.layer("mesh")[:-2])
                    mm[k]={"tick":v.fire_tick,"cost":v.cost,"effect":effect,"utility":utility(effect),"response":bool(effect>EPS),
                           "protected":rms(v.layer("mesh")[-2:]-z.layer("mesh")[-2:]),
                           "local_energy_deficit":float(np.maximum(0,z.layer("energy")-v.layer("energy")).mean()),
                           "spike_changed":bool(np.any(v.layer("spikes")!=z.layer("spikes"))),
                           "source_changes":int(np.count_nonzero(v.layer("source")!=z.layer("source")))}
                mm["fixed"]=mm[fixed_key]
                oracle=max((mm[f"f{t}"] for t in range(1,5)),key=lambda v:(v["response"],v["effect"]))
                need(abs(mm["fixed"]["cost"]-AMP**2)<=1e-12 and
                     abs(mm["learned"]["cost"]-AMP**2)<=1e-12,"equal mandatory pulse cost")
                rows.append({"seed":seed,"context":c,"axis":axis,"sign":sign,"arms":mm,
                             "oracle_response":oracle["response"],"oracle_effect":oracle["effect"],
                             "scores":[score_now(model["params"],features(t,axis,sign,z.pre_refr[t],z.pre_energy[t]))
                                       for t in range(WINDOW)]})
    independent=len(anchors)==len(SEEDS) and all(len(v)==len(SEEDS) for v in base_hashes.values())
    counts={k:sum(r["arms"][k]["response"] for r in rows) for k in ("fixed","learned","e6","e10")}
    counts["oracle"]=sum(r["oracle_response"] for r in rows)
    costs={k:sum(r["arms"][k]["cost"] for r in rows) for k in ("fixed","learned","e6","e10")}
    mean={k:float(np.mean([r["arms"][k]["effect"] for r in rows])) for k in ("fixed","learned","e6","e10")}
    owner={str(s):{k:sum(r["arms"][k]["response"] for r in rows if r["seed"]==s)
                  for k in ("fixed","learned","e6","e10")} for s in SEEDS}
    util={k:float(np.mean([r["arms"][k]["utility"] for r in rows])) for k in ("fixed","learned","e6","e10")}
    owner_util={str(s):{k:float(np.mean([r["arms"][k]["utility"] for r in rows if r["seed"]==s]))
                        for k in ("fixed","learned","e6","e10")} for s in SEEDS}
    pass_gate=bool(independent and util["fixed"]>0 and util["learned"]>=1.10*util["fixed"] and
                   counts["learned"]>=counts["fixed"]-4 and
                   sum(v["learned"]>=v["fixed"] for v in owner_util.values())>=3 and
                   all(v["learned"]>=.75*v["fixed"] for v in owner_util.values()) and
                   all(m["arms"]["learned"]["protected"]<=.10 and
                       m["arms"]["learned"]["local_energy_deficit"]<=.05 for m in rows))
    return {"scope":"fresh CPU fixture physical reachability; not semantic qualification",
            "arms":arms,"ticks":arms*T,"exact_restore":arms,"cases":len(rows),"independent":independent,
            "responses":counts,"input_squared_dose":costs,"mean_mesh_effect":mean,"mean_log_utility":util,"owner_responses":owner,"owner_utility":owner_util,
            "fixed_comparison_qualified":pass_gate,"rows":rows,"runtime_promotion":False}


def run(model):
    validate(model);tape={}
    for s in SEEDS:
        p=NativePlant(s);rr={}
        for c in CONTEXTS:
            x={"off":p.run(c,None).record(),"repeat":p.run(c,None).record(),"cases":{}}
            for axis,sign in DIRECTIONS:
                programs={f"f{t}":Program("F",axis,sign,t) for t in range(1,5)}
                programs.update({"e6":Program("E",axis,sign,6),"e10":Program("E",axis,sign,10),
                                 "learned":PredictiveProgram(axis,sign,model)})
                x["cases"][f"{axis}:{sign}"]={k:p.run(c,v).record() for k,v in programs.items()}
            rr[c]=x
        tape[str(s)]=rr
    report={"model_sha256":model["sha256"],"tape":tape,"result":assess(tape,model)}
    report["sha256"]=pin(report);return report


def verify_s1(report,model):
    need(report["model_sha256"]==model["sha256"] and
         report["sha256"]==pin({k:v for k,v in report.items() if k!="sha256"}),"s1 receipt pin")
    r=assess(report["tape"],model)
    need(pin(r)==pin(report["result"]),"s1 independent recomputation")
    return r


def main():
    import hashlib
    p=argparse.ArgumentParser()
    p.add_argument("--fit",type=Path);p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path);p.add_argument("--verify",type=Path)
    a=p.parse_args()
    if a.fit:
        raw=a.fit.read_bytes();m=fit_model(json.loads(raw),hashlib.sha256(raw).hexdigest())
        validate(m);a.model.write_text(json.dumps(m,indent=2));print(json.dumps(m["cv"],indent=2));print("threshold",m["threshold"])
    else:
        m=json.loads(a.model.read_text())
        if a.verify:r=verify_s1(json.loads(a.verify.read_text()),m)
        else:
            import torch
            torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
            report=run(m);r=verify_s1(report,m)
            a.out.write_text(json.dumps(report,separators=(",",":"),allow_nan=False))
        print(json.dumps({k:v for k,v in r.items() if k!="rows"},indent=2))
if __name__=="__main__":main()
