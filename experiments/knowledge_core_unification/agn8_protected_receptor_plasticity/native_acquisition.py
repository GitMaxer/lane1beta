"""AGN-8: cross-fit actual events -> bounded receiver -> independent CAL.

No target-token labels. A and B have different role identities. HELD has
new contexts for these identities. True native history and stochastic forks
are preserved; the adapter is experimental, not a production learning rule.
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
from native_campaign import (keys,field_for,common_noise,check_endpoints,summarize,
                             compare_retention,aggregate)
from plasticity import context_retention
from receptor import Receiver
from eligibility import acquire,permute_delta
from receiver_adapter import ReceiverAdapter

A=((0,1,2,3),(0,1,12,13))
B=((4,5,6,7),(4,5,14,15))
CAL_A=((0,1,8,9),);CAL_B=((4,5,10,11),)
HELD_A=((0,1,16,17),);HELD_B=((4,5,18,19),)
TRANSFER=((20,21,22,23),)
FIT_PHASES=(1,2,4,8,11,22,55,144)
CAL_PHASES=(3,13,34,89)
HELD_PHASES=(5,17,61,97)
SCALES=(.35,.70,1.)

def fork(q,src,k,seed,anchor,w,field,arm,specs,collect=False):
    with q.evaluation_context(strict_content=True):
        a=ReceiverAdapter(q,mode="typed",seed=seed+2000,arm=arm,specs=specs,
                           contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
        with scoped(q,field,"portable_both") as receipt:
            with observe_actual(q) as diag:r=_actual_tick(q,src,k,"typed",a,learn=False)
            t=r["tick"];draws={z:receipt[(t,z)] for z in r["active_experts"]}
            if set(receipt)!={(t,z) for z in draws} or not draws or a.mesh["tick"]!=t:
                raise RuntimeError("physical event coverage")
            if any(v["background_uniform"] is None or "ou_innovation" not in v or v["ou_n"]<=0 for v in draws.values()):
                raise RuntimeError("stochastic event coverage")
            errors=a.verify_actual(r,diag);events=a.events(r,diag) if collect else {}
            mesh=a.mesh
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError("exact fork rollback")
    return dict(row=r,draws=draws,mesh=mesh,errors=errors,events=events)

def panel(q,src,seed,w,mw,stage,groups,phases,specs,ref,collect=False,restore=False):
    initial=_checkpoint(q);history=ticks=0;rows=[];pairs=[];errors=[];replays=[]
    hist=field_for(seed,"agn8-history",0,0);arms=list(specs)
    z=q.moe_cortex.n_columns;n=q.moe_cortex.neurons_per_column
    features=[[] for _ in range(z)]
    with q.evaluation_context(strict_content=True):
        for ph in phases:
            with scoped(q,hist,"portable_both") as trace:
                while history<ph:
                    r=_actual_tick(q,src,FIT[history%len(FIT)],"stock");history+=1;ticks+=1
                    if any((r["tick"],i) not in trace for i in r["active_experts"]):raise RuntimeError("history stochastic coverage")
            anchor=phase_digest(q)
            for gi,group in enumerate(groups):
                field=field_for(seed,"agn8-"+stage,ph,gi)
                cases={a:[] for a in arms};checks=[]
                for k in keys(group):
                    rr={a:fork(q,src,k,seed,anchor,w,field,a,specs,collect and a==ref) for a in arms}
                    ticks+=len(arms);checks.append(check_endpoints(rr))
                    for a in arms:
                        cases[a].append(rr[a]);errors.extend(rr[a]["errors"])
                    if collect:
                        for i,e in rr[ref]["events"].items():features[i].append(e["feature"])
                role_noise=ctx_noise=0
                for a,c in cases.items():
                    for i in (0,2):
                        if c[i]["row"]["sensory_sha"]!=c[i+1]["row"]["sensory_sha"]:raise RuntimeError("role-swap source mismatch")
                        k,_=common_noise(c[i],c[i+1],same_route=True);role_noise+=k
                        if collect and a==ref:
                            x,y=c[i]["events"],c[i+1]["events"]
                            pairs.append(dict(phase=ph,zones={j:(x[j],y[j]) for j in set(x)&set(y)}))
                    for i,j in ((0,2),(1,3)):
                        k,_=common_noise(c[i],c[j]);ctx_noise+=k
                metrics={};spikes={}
                for a,c in cases.items():metrics[a],spikes[a]=summarize(c,z,n)
                rows.append(dict(phase=ph,group=gi,metrics=metrics,checks=checks,
                    role_noise_slots=role_noise,cross_context_noise_slots=ctx_noise,
                    context_retention={a:context_retention(spikes[ref],spikes[a]) for a in arms},
                    retention={a:compare_retention(cases[ref],cases[a]) for a in arms}))
                if restore and ph==phases[0] and gi==0:
                    m=specs["afterB"]
                    restored=[Receiver.from_state(json.loads(json.dumps(x.state(),allow_nan=False))) for x in m]
                    if any(x.digest()!=y.digest() for x,y in zip(m,restored,strict=True)):
                        raise RuntimeError("receiver persistence digest")
                    # Identical comparison set guarantees same feasible angle.
                    sp=dict(specs,afterB=restored)
                    r=fork(q,src,keys(group)[0],seed,anchor,w,field,"afterB",sp);ticks+=1;errors.extend(r["errors"])
                    orig=cases["afterB"][0]
                    check_endpoints({"afterB":orig,"restored":r})
                    exact=bool(np.array_equal(orig["row"]["spikes"],r["row"]["spikes"]) and
                               np.array_equal(orig["mesh"]["activity"],r["mesh"]["activity"]) and
                               np.array_equal(orig["mesh"]["final"],r["mesh"]["final"]))
                    if not exact:raise RuntimeError("reloaded receiver physical divergence")
                    replays.append(exact)
        if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("native weights modified")
    if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("panel rollback")
    expected=history+len(phases)*len(groups)*4*len(arms)+len(replays)
    if ticks!=expected:raise RuntimeError("physical tick denominator")
    print(stage,seed,"actual",ticks,"margin error",max(errors),flush=True)
    return dict(stage=stage,ticks=ticks,history=history,rows=rows,reference=ref,
                predictor_slots=len(errors),max_realized_margin_error=max(errors),restored_physical=replays),pairs,features

def merge(base,delta,scale):
    return [b.append(d,scale) for b,d in zip(base,delta,strict=True)]
def norm(m):
    return float(np.sqrt(sum(x.norm**2 for x in m)))
def totals(panel,arm):
    rr=[r["retention"][arm] for r in panel["rows"]]
    return {k:sum(r[k] for r in rr) for k in rr[0]}
def elect(cal,old,delta,require_prior=False):
    m=aggregate(cal);res=[]
    for i,scale in enumerate(SCALES):
        name=f"candidate{i}";a=m[name];gain=a["score"]-m["base"]["score"]
        retain=totals(old,name) if old else None
        old_exact=retain is None or (retain["spike_exact"]==retain["mesh_exact"]==retain["total"] and
                                    (not require_prior or retain["old_distinct_pairs"]>0))
        # Positive evidence must occur in >=2 independent calibration phases.
        positive=len({r["phase"] for r in cal["rows"] if r["metrics"][name]["mean_score"]>r["metrics"]["base"]["mean_score"]+1e-12})
        ok=bool(norm(delta)>0 and gain>1e-12 and positive>=2 and
                a["context_sign_available"]>0 and a["context_sign_retained"]==a["context_sign_available"] and old_exact)
        res.append(dict(arm=name,scale=scale,gain=gain,positive_phases=positive,
                        context_sign_retained=a["context_sign_retained"],context_sign_available=a["context_sign_available"],
                        prior=retain,admitted=ok))
    good=[r for r in res if r["admitted"]]
    picked=max(good,key=lambda r:(r["gain"],-r["scale"])) if good else None
    attempted=max(res,key=lambda r:(r["gain"],r["scale"]))
    return picked,attempted,res

def run(seed,root,columns,neurons,device,quick=False):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    q.to(device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
    zero=[Receiver.zero(neurons) for _ in range(columns)];base=zero;allp=[];training=[]
    protected=[[] for _ in range(columns)]
    fp=(1,2,4) if quick else FIT_PHASES;cp=(3,13) if quick else CAL_PHASES;hp=(5,) if quick else HELD_PHASES
    try:
        for name,groups,calgroups in (("A",A,CAL_A),("B",B,CAL_B)):
            fit,pairs,feat=panel(q,src,seed,w,mw,"fit"+name,groups,fp,{"base":base},"base",collect=True);allp.append(fit)
            delta,raw,report=acquire(pairs,columns,neurons,protected)
            specs=dict(base=base,**{f"candidate{i}":merge(base,delta,s) for i,s in enumerate(SCALES)})
            cal,_,cf=panel(q,src,seed,w,mw,"cal"+name,calgroups,cp,specs,"base",collect=name=="A");allp.append(cal)
            old=None
            if name=="B":
                old,_,_=panel(q,src,seed,w,mw,"protectedA",CAL_A,cp,specs,"base");allp.append(old)
            picked,attempted,decisions=elect(cal,old,delta,require_prior=name=="B" and training[0]["accepted_norm"]>0)
            chosen_scale=picked["scale"] if picked else 0.
            attempted_scale=attempted["scale"]
            if picked:base=specs[picked["arm"]]
            training.append(dict(stage=name,zone_evidence=report,proposed_norm=norm(delta),accepted_norm=chosen_scale*norm(delta),
                                 chosen=picked,attempted=attempted,decisions=decisions,
                                 fit_role=aggregate(fit),cal=aggregate(cal)))
            if name=="A":
                afterA=base;attemptedA=specs[attempted["arm"]]
                protected=[f+c for f,c in zip(feat,cf,strict=True)]
            else:
                afterB=base;attemptedB=specs[attempted["arm"]]
                ctrl_scale=chosen_scale or attempted_scale
                permB=merge(afterA,[permute_delta(d,seed+z) for z,d in enumerate(delta)],ctrl_scale)
                rawB=merge(afterA,raw,ctrl_scale)
        specs=dict(fixed=zero,afterA=afterA,afterB=afterB,attemptedA=attemptedA,
                   attemptedB=attemptedB,permutedB=permB,unprotectedB=rawB)
        results={}
        for name,groups,ref in (("heldA",HELD_A,"afterA"),("heldB",HELD_B,"afterA"),("transfer",TRANSFER,"fixed")):
            p,_,_=panel(q,src,seed,w,mw,name,groups,hp,specs,ref,restore=name=="heldA");allp.append(p)
            results[name]=dict(metrics=aggregate(p),prior_retention={a:totals(p,a) for a in specs})
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("entire campaign rollback")
        checks=[c for p in allp for r in p["rows"] for c in r["checks"]]
        total=sum(p["ticks"] for p in allp)
        # 2*(144+8*2*4) + 3*(89+4*4*4) + 3*(97+4*4*7)+1
        if not quick and total!=1503:raise RuntimeError(f"physical denominator {total}")
        a,b=results["heldA"]["metrics"],results["heldB"]["metrics"];old=results["heldA"]["prior_retention"]["afterB"]
        # Non-vacuous acquired skill proxy, not a language skill claim.
        qualifiedA=bool(training[0]["accepted_norm"]>0 and a["afterA"]["score"]>a["fixed"]["score"] and a["afterA"]["distinct"]>0)
        qualifiedB=bool(qualifiedA and training[1]["accepted_norm"]>0 and b["afterB"]["score"]>b["afterA"]["score"] and
                        old["spike_exact"]==old["mesh_exact"]==old["total"] and old["old_distinct_pairs"]>0)
        return dict(seed=seed,columns=columns,neurons=neurons,device=device,actual_ticks=total,quick=quick,
                    stochastic=True,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,training=training,
                    checks={k:sum(c[k] for c in checks) for k in checks[0]},
                    realized_margin_slots=sum(p["predictor_slots"] for p in allp),
                    max_realized_margin_error=max(p["max_realized_margin_error"] for p in allp),
                    results=results,qualified_A=qualifiedA,qualified_B_retaining_A=qualifiedB,
                    receiver_bytes=sum(x.nbytes for x in afterB),receiver_ranks=[x.rank for x in afterB],
                    receiver_sha=[x.digest() for x in afterB],phase_panels=allp,rollback=True)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--columns",type=int,default=4);p.add_argument("--neurons",type=int,default=64);p.add_argument("--device",choices=("cpu","cuda"),default="cpu");p.add_argument("--quick",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("actual CUDA required")
    with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick)
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k not in ("phase_panels","training","results")},allow_nan=False),flush=True)
