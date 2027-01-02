"""AGN-7 paired stochastic causal interventions on actual Flat owners.

FIT A/B, independent CAL identities and phases, independent HELD combinations.
Same owner state, one physical tick per exposure, identical field addresses
for all interventions. Native stock history is stepped normally, not forced.
Held outcomes never select an update. Data are compact scalar aggregates only.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import digest
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest,CONTACT_BUDGET,DOSE_FRACTION
from mesh_replay import MeshTyped
from mesh_trajectory import mesh_weights
from ziwago.core.local_rng import derive_noise_seed
from random_field import Field
from native_scope import scoped
from geometry import project_gains
from plasticity import contrast_scores,context_retention,perturbation,elect,permute_delta,gate
from tangent_adapter import TangentAdapter
from agn2_native.phys_trace import observe_actual

A=(0,1,2,3);B=(4,5,6,7)
CAL=(8,9,10,11)
HELD=((16,17,18,19),(20,21,22,23))
FIT_PHASES=(1,7,22,55)
CAL_PHASES=(3,13,34)
HELD_PHASES=(5,17,89)
UNTYPED={"stock","flat","typed"}

def keys(panel):
    a,b,c,d=panel
    return ((a,b,c),(b,a,c),(a,b,d),(b,a,d))

def field_for(seed,stage,phase,group):
    return Field(derive_noise_seed(seed,"AGN7-stochastic-causal-v1",stage,str(phase),str(group)))

def event_array(r,zones,neurons):
    a=np.asarray(r["spikes"])
    if a.shape!=(zones,1,neurons):raise RuntimeError("native batch-one event shape")
    return (a[:,0,:]!=0).astype(np.int8)

def fork(q,src,key,seed,anchor,w,field,arm,specs):
    kwargs=dict(seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    with q.evaluation_context(strict_content=True):
        if arm=="stock":a=MeshTyped(q,mode="disabled",**kwargs);mode="disabled"
        elif arm in ("flat","typed"):a=MeshTyped(q,mode=arm,**kwargs);mode=arm
        else:a=TangentAdapter(q,mode="typed",arm=arm,specs=specs,**kwargs);mode="typed"
        with scoped(q,field,"portable_both") as receipt:
            with observe_actual(q) as diag:
                r=_actual_tick(q,src,key,mode,a,learn=False)
            t=r["tick"]
            draws={z:receipt[(t,z)] for z in r["active_experts"]}
            if set(receipt)!={(t,z) for z in draws} or not draws:
                raise RuntimeError("unmatched actual stochastic zone receipts")
            for br in r["branches"]:
                z=br["zone"]
                actual=diag[(t,z)]
                if not np.array_equal(np.asarray(br["tree_conductance"]),actual["g_tree"]):
                    raise RuntimeError("actual somatic path did not consume tangent conductance")
                if not np.array_equal(np.asarray(br["soma_spikes"])!=0,actual["emitted"]!=0):
                    raise RuntimeError("actual emitted soma identity mismatch")
            for z,v in draws.items():
                if v["background_uniform"] is None or "ou_innovation" not in v or v["ou_n"]<=0:
                    raise RuntimeError("actual common physical random field absent")
                if not q.moe_cortex.columns[z].pyr.cfg.stochastic:raise RuntimeError("OU disabled")
        if a.mesh["tick"]!=t:raise RuntimeError("stale physical MESH")
        mesh=a.mesh
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError("same-state fork rollback")
    return dict(row=r,draws=draws,mesh=mesh)

def common_noise(a,b,*,same_route=False):
    x,y=a["draws"],b["draws"]
    if same_route and set(x)!=set(y):raise RuntimeError("route changed in same-source comparison")
    slots=set(x)&set(y);mask_equal=0
    for z in slots:
        for k in ("background_uniform","ou_innovation"):
            if x[z][k]!=y[z][k]:raise RuntimeError("common random draw differs")
        equal=x[z]["background_mask"]==y[z]["background_mask"]
        if x[z]["background_rate"]==y[z]["background_rate"] and not equal:
            raise RuntimeError("same probability and random address but mask differs")
        mask_equal+=int(equal)
    return len(slots),mask_equal

def check_endpoints(cases):
    """Same source/owner/dose, same stored native tree g, exactly one angle
    shared by all non-stock/flat/typed proposals on the observed tick.
    Pair angle is matched between operators, not necessarily different sources.
    """
    names=list(cases);ref=cases[names[0]];slots=mask_equal=angles=admitted=0
    rotations=[k for k in names if k not in UNTYPED]
    for k in names[1:]:
        r=cases[k]
        if r["row"]["tick"]!=ref["row"]["tick"] or r["row"]["sensory_sha"]!=ref["row"]["sensory_sha"]:
            raise RuntimeError("physical time or cue mismatch")
        n,m=common_noise(ref,r,same_route=True);slots+=n;mask_equal+=m
    dose_slots=0
    if "flat" in cases and "typed" in cases:
        for x,y in zip(cases["flat"]["row"]["branches"],cases["typed"]["row"]["branches"],strict=True):
            if x["zone"]!=y["zone"] or abs(x["matched_requested"]-y["matched_requested"])>1e-12 or abs(x["delivered_norm"]-y["delivered_norm"])>2e-6:
                raise RuntimeError("flat/typed delivered dose mismatch")
            dose_slots+=1
    if rotations:
        first=cases[rotations[0]]["row"]["branches"]
        for z,r in enumerate(first):
            if r["tangent_angle"]>0:admitted+=1
        for k in rotations[1:]:
            b=cases[k]["row"]["branches"]
            for x,y in zip(first,b,strict=True):
                for key in ("zone","source","afferent_sha","delivered","tree_before_tangent","tangent_angle"):
                    if x[key]!=y[key]:raise RuntimeError("unmatched physical tangent action: "+key)
                if abs(x["tangent_delta_norm"]-y["tangent_delta_norm"])>3e-6:
                    raise RuntimeError("unmatched tangent dose")
                angles+=1
        if "typed" in cases:
            for x,y in zip(first,cases["typed"]["row"]["branches"],strict=True):
                if x["tree_before_tangent"]!=y["tree_conductance"] or x["delivered"]!=y["delivered"]:
                    raise RuntimeError("typed baseline changed before tangent")
    return dict(common_noise_slots=slots,background_mask_equal=mask_equal,
                matched_angle_slots=angles,flat_typed_dose_slots=dose_slots,admitted_slots=admitted,
                possible_slots=(len(cases[rotations[0]]["row"]["branches"]) if rotations else 0))

def cosine(x,y):
    x=np.asarray(x,float).ravel();y=np.asarray(y,float).ravel()
    den=np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/den) if den>1e-12 else 0.

def pair_summary(x,y):
    d=np.asarray(x["row"]["spikes"])!=np.asarray(y["row"]["spikes"])
    m0=x["mesh"]["activity"].astype(float);m1=y["mesh"]["activity"].astype(float)
    return dict(bits=int(d.sum()),equal_count=x["row"]["spike_count"]==y["row"]["spike_count"],
                counts=[x["row"]["spike_count"],y["row"]["spike_count"]],
                mesh_difference=float(np.linalg.norm(m0-m1)),
                mesh_final_changed=int(np.count_nonzero(x["mesh"]["final"]!=y["mesh"]["final"])))

def summarize(cases,zones,neurons):
    sp=np.stack([event_array(x["row"],zones,neurons) for x in cases])
    a,b,c,d=sp.astype(float)
    score,support=contrast_scores(sp)
    pairs=[pair_summary(cases[i],cases[i+1]) for i in (0,2)]
    mesh=[x["mesh"]["activity"].astype(float) for x in cases]
    cond=bool(np.any(a!=b) and np.any(c!=d))
    return dict(score=score.tolist(),support=support.tolist(),mean_score=float(score.mean()),
                both_nonzero=cond,spike_cosine=cosine(a-b,c-d),
                mesh_cosine=cosine(mesh[0]-mesh[1],mesh[2]-mesh[3]),
                pairs=pairs,context_bits=int(np.count_nonzero(a!=c)+np.count_nonzero(b!=d)),
                context_mesh_nonzero=int(not np.array_equal(mesh[0],mesh[2]))+int(not np.array_equal(mesh[1],mesh[3])),
                physical_ns=sum(x["row"]["physical_ns"] for x in cases),
                tangent_math_ns=sum(r.get("tangent_math_ns",0) for x in cases for r in x["row"]["branches"]),
                load=float(np.mean([x["row"]["observed_load"] for x in cases])),
                atp_drop=float(np.mean([np.mean(np.asarray(x["row"]["chemistry_before_atp"])-np.asarray(x["row"]["chemistry_after_atp"])) for x in cases]))),sp

def chemical(cases,zones):
    samples=[[] for _ in range(zones)]
    for x in cases:
        for r in x["row"]["branches"]:
            c=r["chemistry"]
            v=c["atp"]*(1.-c["ado"])*(.25+.75*c["da"]) if c["awake"] else 0.
            samples[r["zone"]].append(v)
    # No update for a zone without actual exposure.
    return np.array([np.mean(s) if s else 0. for s in samples])

def compare_retention(a,b):
    # Exact native patterns and MESH including final source, no float tolerance.
    exact_sp=sum(np.array_equal(x["row"]["spikes"],y["row"]["spikes"]) for x,y in zip(a,b,strict=True))
    exact_m=sum(np.array_equal(x["mesh"]["activity"],y["mesh"]["activity"]) and
                np.array_equal(x["mesh"]["final"],y["mesh"]["final"]) for x,y in zip(a,b,strict=True))
    nonzero=sum(pair_summary(a[i],a[i+1])["bits"]>0 for i in (0,2))
    return dict(spike_exact=exact_sp,mesh_exact=exact_m,total=len(a),old_distinct_pairs=nonzero)

def run_panel(q,src,seed,w,mw,stage,panels,phases,arms,specs,*,train=False,noise_probe=False):
    zones=q.moe_cortex.n_columns;neurons=q.moe_cortex.neurons_per_column
    initial=_checkpoint(q);history=0;ticks=0;rows=[];observations=[]
    # Distinct candidate phases use distinct fields; stock history uses its own
    # stable field. Genuine fork events are not inserted into the main history.
    hist_field=field_for(seed,"history",0,0)
    with q.evaluation_context(strict_content=True):
        for ph in phases:
            if history<ph:
                with scoped(q,hist_field,"portable_both") as rnoise:
                    while history<ph:
                        r=_actual_tick(q,src,FIT[history%len(FIT)],"stock");history+=1;ticks+=1
                        if any((r["tick"],z) not in rnoise for z in r["active_experts"]):
                            raise RuntimeError("history stochastic receipt absent")
            anchor=phase_digest(q)
            for gi,panel in enumerate(panels):
                f=field_for(seed,stage,ph,gi)
                cases={a:[] for a in arms};checks=[]
                for k in keys(panel):
                    d={a:fork(q,src,k,seed,anchor,w,f,a,specs) for a in arms}
                    ticks+=len(arms);checks.append(check_endpoints(d))
                    for a in arms:cases[a].append(d[a])
                # Same unordered cue in each swapped pair; actual random streams
                # shared, even across different contexts at any common zone.
                role_slots=role_masks=cross_context_slots=0
                for a,c in cases.items():
                    for i in (0,2):
                        if c[i]["row"]["sensory_sha"]!=c[i+1]["row"]["sensory_sha"]:
                            raise RuntimeError("unordered role-swap sensory collision not matched")
                        n,m=common_noise(c[i],c[i+1],same_route=True);role_slots+=n;role_masks+=m
                    for i,j in ((0,2),(1,3)):
                        n,_=common_noise(c[i],c[j]);cross_context_slots+=n
                metrics={};spikes={}
                for a,c in cases.items():metrics[a],spikes[a]=summarize(c,zones,neurons)
                row=dict(phase=ph,group=gi,metrics=metrics,checks=checks,
                         role_noise_slots=role_slots,role_background_mask_equal=role_masks,
                         cross_context_noise_slots=cross_context_slots)
                base="base" if "base" in cases else ("typed" if "typed" in cases else "afterA")
                row["context_retention"]={a:context_retention(spikes[base],spikes[a]) for a in arms}
                if train:
                    observations.append(dict(**{a:(metrics[a]["score"],metrics[a]["support"]) for a in ("base","plus","minus")},
                                             chemistry=chemical(cases["base"],zones)))
                if "candidate" in cases:row["candidate_retention"]=compare_retention(cases["base"],cases["candidate"])
                if "afterA" in cases and "afterB" in cases:
                    row["A_B_retention"]=compare_retention(cases["afterA"],cases["afterB"])
                    if "permuted" in cases:row["A_perm_retention"]=compare_retention(cases["afterA"],cases["permuted"])
                if noise_probe and gi==0:
                    key=keys(panel)[0];ref=cases["dual0"][0]
                    exact=fork(q,src,key,seed,anchor,w,f,"dual0",specs)
                    independent=fork(q,src,key,seed,anchor,w,field_for(seed,stage+"-independent-noise",ph,gi),"dual0",specs)
                    ticks+=2
                    if not np.array_equal(ref["row"]["spikes"],exact["row"]["spikes"]) or not np.array_equal(ref["mesh"]["activity"],exact["mesh"]["activity"]) or not np.array_equal(ref["mesh"]["final"],exact["mesh"]["final"]):
                        raise RuntimeError("same-input/common-field physical replay failed")
                    common_noise(ref,exact,same_route=True)
                    row["noise_probe"]=dict(common=pair_summary(ref,exact),independent=pair_summary(ref,independent))
                rows.append(row)
        if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("native weights changed")
    if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:
        raise RuntimeError("panel history rollback failure")
    print(stage,seed,"actual",ticks,"history",history,"cases",len(rows),flush=True)
    return dict(stage=stage,ticks=ticks,history=history,rows=rows),observations

def calibrate(panel,old_panel=None):
    rows=panel["rows"]
    retained=sum(r["context_retention"]["candidate"][0] for r in rows)
    available=sum(r["context_retention"]["candidate"][1] for r in rows)
    exact=True;old_summary=None
    if old_panel is not None:
        rr=[r["candidate_retention"] for r in old_panel["rows"]]
        old_summary={k:sum(r[k] for r in rr) for k in rr[0]}
        exact=old_summary["spike_exact"]==old_summary["mesh_exact"]==old_summary["total"]
    ok,r=gate([v["metrics"]["base"]["mean_score"] for v in rows],
              [v["metrics"]["candidate"]["mean_score"] for v in rows],retained,available,exact)
    return ok,dict(**r,old_retention=old_summary)

def aggregate(panel):
    rows=panel["rows"];out={}
    for a in rows[0]["metrics"]:
        mm=[r["metrics"][a] for r in rows];pairs=[p for m in mm for p in m["pairs"]]
        nonzero=[m for m in mm if m["both_nonzero"]]
        old=sum(r["context_retention"][a][1] for r in rows)
        retain=sum(r["context_retention"][a][0] for r in rows)
        out[a]=dict(role_pairs=len(pairs),distinct=sum(p["bits"]>0 for p in pairs),
                    equal_count_distinct=sum(p["bits"]>0 and p["equal_count"] for p in pairs),
                    unconditional_spike_cosine=float(np.mean([m["spike_cosine"] for m in mm])),
                    conditional_spike_cosine=float(np.mean([m["spike_cosine"] for m in nonzero])) if nonzero else None,
                    conditional_denominator=len(nonzero),context_groups=len(mm),
                    unconditional_mesh_cosine=float(np.mean([m["mesh_cosine"] for m in mm])),
                    score=float(np.mean([m["mean_score"] for m in mm])),
                    context_sign_retained=retain,context_sign_available=old,
                    context_bits=sum(m["context_bits"] for m in mm),
                    physical_ns=sum(m["physical_ns"] for m in mm),
                    math_ns=sum(m["tangent_math_ns"] for m in mm),
                    mean_load=float(np.mean([m["load"] for m in mm])),
                    mean_atp_drop=float(np.mean([m["atp_drop"] for m in mm])))
    return out

def run(seed,root,columns,neurons,device,quick=False):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    q.to(device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
    zero=np.zeros((columns,7));base=zero.copy();panels=[];training=[];after=[]
    FPH=(1,7) if quick else FIT_PHASES;CPH=(3,) if quick else CAL_PHASES;HPH=(5,) if quick else HELD_PHASES
    try:
        for stage,group in (("A",A),("B",B)):
            delta=perturbation(columns,derive_noise_seed(seed,"AGN7-proposal",stage))
            spec=dict(base=("dual",base),plus=("dual",project_gains(base+.20*delta)),minus=("dual",project_gains(base-.20*delta)))
            fit,obs=run_panel(q,src,seed,w,mw,"fit"+stage,[group],FPH,["base","plus","minus"],spec,train=True)
            candidate,learn=elect(base,delta,obs);panels.append(fit)
            spec=dict(base=("dual",base),candidate=("dual",candidate))
            cal,_=run_panel(q,src,seed,w,mw,"cal"+stage,[CAL],CPH,["base","candidate"],spec);panels.append(cal)
            old=None
            if stage=="B":
                old,_=run_panel(q,src,seed,w,mw,"B-protected-A",[A],CPH,["base","candidate"],spec);panels.append(old)
            ok,gate_r=calibrate(cal,old)
            if ok:base=candidate.copy()
            training.append(dict(stage=stage,proposal=learn,gate=gate_r,accepted_norm=float(np.linalg.norm(base-(after[-1] if after else zero)))))
            after.append(base.copy())
            if stage=="B":proposed_B=candidate.copy()
        afterA,afterB=after
        perm=permute_delta(afterA,afterB)
        spec={name:(mode,m) for name,mode,m in (
            ("full","full",zero),("role","role",zero),("dual0","dual",zero),("afterA","dual",afterA),
            ("afterB","dual",afterB),("attemptedB","dual",proposed_B),("permuted","dual",perm),
            ("wrong","wrong",zero),("random","random",zero))}
        held,_=run_panel(q,src,seed,w,mw,"held",HELD,HPH,["stock","flat","typed"]+list(spec),spec,noise_probe=True)
        panels.append(held)
        oldspec={a:spec[a] for a in ("afterA","afterB","permuted")}
        old,_=run_panel(q,src,seed,w,mw,"old-A-independent-phase",[A],HPH,list(oldspec),oldspec);panels.append(old)
        if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError("whole experiment rollback")
        totals=[r["A_B_retention"] for r in old["rows"]]
        checks=[c for p in panels for r in p["rows"] for c in r["checks"]]
        return dict(seed=seed,device=device,columns=columns,neurons=neurons,stochastic=True,quick=quick,
                    actual_ticks=sum(p["ticks"] for p in panels),source_sha=src.table_sha,cue_sha=src.cue_sha,
                    weight_sha=w,training=training,held=aggregate(held),
                    old_A_retention={k:sum(r[k] for r in totals) for k in totals[0]},
                    checks={k:sum(c[k] for c in checks) for k in checks[0]},
                    matched_role_noise_slots=sum(r["role_noise_slots"] for p in panels for r in p["rows"]),
                    matched_context_noise_slots=sum(r["cross_context_noise_slots"] for p in panels for r in p["rows"]),
                    noise_probes=[r["noise_probe"] for r in held["rows"] if "noise_probe" in r],
                    phase_panels=panels,rollback=True)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True);p.add_argument("--columns",type=int,default=4)
    p.add_argument("--neurons",type=int,default=64);p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--quick",action="store_true");p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("actual CUDA required")
    with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick)
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k!="phase_panels"},allow_nan=False),flush=True)
