"""Focused followup to AGN7A's no-update result.
Two independent larger probe directions and expected stochastic receptivity;
protected old A and independent CAL before any accepted B write.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from agn2_native.phys_trace import observe_actual
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest,CONTACT_BUDGET,DOSE_FRACTION
from source_panel import ExpandedSource,FIT
from scaled_owner import scaled_owner
from mesh_trajectory import mesh_weights
from native_scope import scoped
from ziwago.core.local_rng import derive_noise_seed
from geometry import project_gains
from plasticity import perturbation,elect,permute_delta,context_retention
from native_campaign import (A,B,CAL,HELD,keys,field_for,common_noise,check_endpoints,
                              summarize,chemical,compare_retention,calibrate,aggregate)
from receptive_adapter import ReceptiveAdapter

def fork(q,src,k,seed,anchor,w,field,arm,specs):
    with q.evaluation_context(strict_content=True):
        a=ReceptiveAdapter(q,mode="typed",seed=seed+2000,arm=arm,specs=specs,
                           contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
        with scoped(q,field,"portable_both") as receipt:
            with observe_actual(q) as diag:r=_actual_tick(q,src,k,"typed",a,learn=False)
            t=r["tick"];draws={z:receipt[(t,z)] for z in r["active_experts"]}
            if set(receipt)!={(t,z) for z in draws} or not draws or a.mesh["tick"]!=t:raise RuntimeError("actual event coverage")
            if any(v["background_uniform"] is None or "ou_innovation" not in v for v in draws.values()):raise RuntimeError("noise coverage")
            err=a.verify_actual(r,diag)
            mesh=a.mesh
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError("exact same-state rollback")
    return dict(row=r,draws=draws,mesh=mesh,errors=err)

def panel(q,src,seed,w,mw,stage,groups,phases,arms,specs):
    initial=_checkpoint(q);history=ticks=0;rows=[];obs=[];errors=[];receptive=[]
    hist=field_for(seed,"receptivity-history",0,0)
    z=q.moe_cortex.n_columns;n=q.moe_cortex.neurons_per_column
    with q.evaluation_context(strict_content=True):
        for ph in phases:
            if history<ph:
                with scoped(q,hist,"portable_both") as trace:
                    while history<ph:
                        r=_actual_tick(q,src,FIT[history%len(FIT)],"stock");history+=1;ticks+=1
                        if any((r["tick"],i) not in trace for i in r["active_experts"]):raise RuntimeError("history noise coverage")
            anchor=phase_digest(q)
            for gi,group in enumerate(groups):
                f=field_for(seed,"receptivity-"+stage,ph,gi);cases={a:[] for a in arms};checks=[]
                for k in keys(group):
                    rr={a:fork(q,src,k,seed,anchor,w,f,a,specs) for a in arms}
                    ticks+=len(arms);checks.append(check_endpoints(rr))
                    for a in arms:
                        cases[a].append(rr[a]);errors.extend(rr[a]["errors"])
                    ref=rr[arms[0]]["row"]["branches"]
                    receptive.extend((b["high_receptivity"],b["receptivity_max"],b["mean_expected_sd"],b["mean_local_reach"]) for b in ref)
                    # Current pre-tree distribution identical for all operators
                    # on same source; only post-tree direction changed.
                    for a in arms[1:]:
                        for x,y in zip(ref,rr[a]["row"]["branches"],strict=True):
                            if any(x[k]!=y[k] for k in ("zone","receptivity_max","receptivity_mean","mean_expected_sd","mean_local_reach")):
                                raise RuntimeError("antecedent distribution changed across arms")
                role_noise=0;ctx_noise=0
                for a,c in cases.items():
                    for i in (0,2):
                        if c[i]["row"]["sensory_sha"]!=c[i+1]["row"]["sensory_sha"]:raise RuntimeError("role-swap source mismatch")
                        k,_=common_noise(c[i],c[i+1],same_route=True);role_noise+=k
                    for i,j in ((0,2),(1,3)):
                        k,_=common_noise(c[i],c[j]);ctx_noise+=k
                metrics={};spikes={}
                for a,c in cases.items():metrics[a],spikes[a]=summarize(c,z,n)
                base="base" if "base" in cases else ("typed" if "typed" in cases else "afterA")
                row=dict(phase=ph,group=gi,metrics=metrics,checks=checks,role_noise_slots=role_noise,
                    cross_context_noise_slots=ctx_noise,context_retention={a:context_retention(spikes[base],spikes[a]) for a in arms})
                if "candidate" in cases:row["candidate_retention"]=compare_retention(cases["base"],cases["candidate"])
                if "afterA" in cases:row["A_B_retention"]=compare_retention(cases["afterA"],cases["afterB"])
                if stage=="fitB":
                    obs.append(dict(**{a:(metrics[a]["score"],metrics[a]["support"]) for a in arms},
                                    chemistry=chemical(cases["base"],z)))
                rows.append(row)
        if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("native weights changed")
    if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("whole-panel rollback")
    print(stage,seed,"actual",ticks,"max realized margin error",max(errors),flush=True)
    return dict(stage=stage,ticks=ticks,history=history,rows=rows,
                predictor_slots=len(errors),max_realized_margin_error=max(errors),
                antecedent_slots=len(receptive),high_receptivity_cells=sum(v[0] for v in receptive),
                max_receptivity=max(v[1] for v in receptive),mean_expected_sd=float(np.mean([v[2] for v in receptive])),
                mean_linearized_reach=float(np.mean([v[3] for v in receptive]))),obs

def multi_elect(base,steps,obs):
    candidates=[];reports=[];gains=[]
    for i,step in enumerate(steps):
        rows=[dict(base=r["base"],plus=r[f"plus{i}"],minus=r[f"minus{i}"],chemistry=r["chemistry"]) for r in obs]
        c,r=elect(base,step,rows)
        candidates.append(c);reports.append(r)
        gains.append(np.array([p if s>0 else m if s<0 else 0. for s,p,m in zip(r["signs"],r["plus_gain"],r["minus_gain"])]))
    choose=np.argmax(np.stack(gains),axis=0)
    out=base.copy()
    for z,i in enumerate(choose):
        if gains[i][z]>1e-12:out[z]=candidates[i][z]
    return out,dict(brackets=reports,chosen=choose.tolist(),proposed_norm=float(np.linalg.norm(out-base)))

def run(seed,root,columns,neurons,device,quick=False):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    q.to(device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
    zero=np.zeros((columns,7));steps=[perturbation(columns,derive_noise_seed(seed,"AGN7B-direction",str(i))) for i in range(2)]
    fit_ph=(1,7) if quick else (1,7,22,55);cal_ph=(3,) if quick else (3,13,34)
    held_ph=(5,) if quick else (5,17,61,97,144);old_ph=(5,) if quick else (5,17,61)
    allp=[]
    try:
        spec={"base":("dual_sus",zero)}
        for i,s in enumerate(steps):
            spec[f"plus{i}"]=("dual_sus",project_gains(zero+.45*s))
            spec[f"minus{i}"]=("dual_sus",project_gains(zero-.45*s))
        fit,obs=panel(q,src,seed,w,mw,"fitB",[B],fit_ph,list(spec),spec);allp.append(fit)
        proposal,learn=multi_elect(zero,steps,obs)
        spec=dict(base=("dual_sus",zero),candidate=("dual_sus",proposal))
        cal,_=panel(q,src,seed,w,mw,"calB",[CAL],cal_ph,list(spec),spec);allp.append(cal)
        old,_=panel(q,src,seed,w,mw,"protectedA",[A],cal_ph,list(spec),spec);allp.append(old)
        ok,gr=calibrate(cal,old);learned=proposal if ok else zero.copy();perm=permute_delta(zero,learned)
        modes=("full","role","dual","random","full_sus","role_sus","dual_sus","wrong_sus","random_sus")
        spec={a:(a,zero) for a in modes}
        spec.update(learned=("dual_sus",learned),attempted=("dual_sus",proposal),permuted=("dual_sus",perm))
        held,_=panel(q,src,seed,w,mw,"held",HELD,held_ph,["typed"]+list(spec),spec);allp.append(held)
        oldspec=dict(afterA=("dual_sus",zero),afterB=("dual_sus",learned),permuted=("dual_sus",perm))
        ret,_=panel(q,src,seed,w,mw,"old-A-independent",[A],old_ph,list(oldspec),oldspec);allp.append(ret)
        if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError("full rollback")
        rr=[r["A_B_retention"] for r in ret["rows"]]
        checks=[c for p in allp for r in p["rows"] for c in r["checks"]]
        total=sum(p["ticks"] for p in allp)
        if not quick and total!=1012:raise RuntimeError("physical denominator")
        return dict(seed=seed,columns=columns,neurons=neurons,device=device,actual_ticks=total,quick=quick,
                    stochastic=True,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,
                    training=learn,gate=gr,accepted_norm=float(np.linalg.norm(learned)),
                    checks={k:sum(c[k] for c in checks) for k in checks[0]},
                    realized_margin_slots=sum(p["predictor_slots"] for p in allp),
                    max_realized_margin_error=max(p["max_realized_margin_error"] for p in allp),
                    held=aggregate(held),old_retention={k:sum(r[k] for r in rr) for k in rr[0]},
                    phase_panels=allp,rollback=True)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--columns",type=int,default=4);p.add_argument("--neurons",type=int,default=64);p.add_argument("--device",choices=("cpu","cuda"),default="cpu");p.add_argument("--quick",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("actual CUDA required")
    with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick)
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k!="phase_panels"},allow_nan=False),flush=True)
