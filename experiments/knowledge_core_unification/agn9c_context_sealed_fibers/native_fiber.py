"""Opt-in native cohort: FIT only -> CAL -> confirm -> HELD.
A/B/C start with independent zero maps. No durable write is made, even when
a candidate passes: sequential old-skill proof is a subsequent experiment.
"""
import argparse,json,tempfile,time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import receiver_adapter as ra
from native_block_inverse import capture_fit
from native_shared_state import (WideSource,scaled_owner,_checkpoint,_native_sha,
    mesh_weights,panel,aggregate,FIT,CAL,HELD,NAMES,FP,CP,HP,CONFIRM,CONF_PHASE,arm_gate)
from receptor import Receiver
from eligibility import permute_delta
from sealed_fiber import FiberMap,pack
from sealed_contrast_credit import acquire_zone

ARMS=("base","learned","shuffled","static","unlocked")

@contextmanager
def scoped_fiber():
    distribution=ra.distribution;old_pack=ra.receiver_pack
    opened=None
    stats=dict(pack_calls=0,active_calls=0,changed_locked=0,max_context_error=0.,
               max_chord_error=0.,max_locked_error=0.,correction_norm_min=None,
               correction_norm_max=0.,reasons={},changed_cells={k:0 for k in ARMS[1:]})
    def dist(pre,g):
        nonlocal opened
        opened=pre.base.open_mask.detach().cpu().numpy().reshape(-1).astype(bool).copy()
        return distribution(pre,g)
    def packed(g,alpha,branch,ff,contacts,weights,maps):
        nonlocal opened
        if opened is None:raise RuntimeError("no antecedent open mask")
        ys,a,d,chart=pack(g,alpha,branch,ff,contacts,weights,maps,opened);opened=None
        f=chart["fiber"];stats["pack_calls"]+=1
        stats["reasons"][f["reason"]]=stats["reasons"].get(f["reason"],0)+1
        if f["active"]:
            stats["active_calls"]+=1
            stats["changed_locked"]+=f["changed_locked"]
            for k in ("context_error","chord_error","locked_error"):
                stats["max_"+k]=max(stats["max_"+k],f[k])
            norms=[float(np.linalg.norm(ys[k].astype(float)-ys["base"])) for k in ARMS[1:]]
            if max(norms)-min(norms)>3e-6:raise RuntimeError("unmatched correction dose")
            stats["correction_norm_min"]=min(norms) if stats["correction_norm_min"] is None else min(stats["correction_norm_min"],*norms)
            stats["correction_norm_max"]=max(stats["correction_norm_max"],*norms)
            for k in ARMS[1:]:stats["changed_cells"][k]+=int(np.count_nonzero(ys[k]!=ys["base"]))
        return ys,a,d,chart
    ra.distribution=dist;ra.receiver_pack=packed
    try:yield stats
    finally:ra.distribution=distribution;ra.receiver_pack=old_pack

def evaluate(q,src,seed,w,mw,stage,groups,phases,specs):
    with scoped_fiber() as stats:
        p,_,_=panel(q,src,seed,w,mw,stage,groups,phases,specs,"base")
    # Each pack evaluates all matched arms, once for each physical fork.
    # These are repeated design computations, not independent ticks/cells.
    if stats["pack_calls"]%len(ARMS) or stats["active_calls"]%len(ARMS):
        raise RuntimeError("pack cohort mismatch")
    stats["matched_physical_slots"]=stats["pack_calls"]//len(ARMS)
    stats["active_physical_slots"]=stats["active_calls"]//len(ARMS)
    p["fiber"]=stats
    gates={a:arm_gate(p,a) for a in ARMS[1:]}
    metrics=aggregate(p)
    changes={}
    for a in ARMS[1:]:
        rr=[r["retention"][a] for r in p["rows"]]
        changes[a]=dict(spike_changed=sum(r["total"]-r["spike_exact"] for r in rr),
                        mesh_changed=sum(r["total"]-r["mesh_exact"] for r in rr))
    good=bool(stats["active_physical_slots"]>0 and gates["learned"]["calibrated"]
        and gates["learned"]["gain"]>max(gates[k]["gain"] for k in ARMS[2:])+1e-12
        and metrics["learned"]["distinct"]>0 and changes["learned"]["spike_changed"]>0
        and changes["learned"]["mesh_changed"]>0)
    return p,dict(passed=good,gates=gates,metrics=metrics,changes=changes,fiber=stats)

def run(seed,root,columns,neurons,device):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    allp=[];stages=[];started=time.perf_counter()
    try:
        if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):
            raise ValueError("empty branch")
        q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
        base=[Receiver.zero(neurons) for _ in range(columns)]
        for i,name in enumerate(NAMES):
            with capture_fit():
                fp,pairs,_=panel(q,src,seed,w,mw,"sealed-fiber-fit"+name,FIT[i],FP,dict(base=base),"base",collect=True)
            allp.append(fp)
            fit=[acquire_zone(pairs,z,neurons) for z in range(columns)]
            deltas,seals,evidence=zip(*fit,strict=True)
            norm=float(np.sqrt(sum(x.norm**2 for x in deltas)))
            stage=dict(stage=name,evidence=evidence,proposed_norm=norm,
                proposed_bytes=sum(x.nbytes+s.nbytes for x,s in zip(deltas,seals,strict=True)),
                qualified=False,cal=None,confirm=None,held=None,reason="no_feasible_credit")
            stages.append(stage)
            if norm<=1e-12:
                print(name,"no feasible credit; CAL not run",flush=True);continue
            specs=dict(base=base)
            for arm in ARMS[1:]:
                specs[arm]=[FiberMap(permute_delta(d,seed+100*i+z) if arm=="shuffled" else d,s,arm)
                            for z,(d,s) in enumerate(zip(deltas,seals,strict=True))]
            # No FIT stochastic innovation survives into live receptor inputs.
            del pairs
            p,cal=evaluate(q,src,seed,w,mw,"sealed-fiber-cal"+name,[CAL[i]],CP,specs)
            allp.append(p);stage.update(cal=cal,reason="cal_rejected")
            if not cal["passed"]:continue
            p,con=evaluate(q,src,seed,w,mw,"sealed-fiber-confirm"+name,CONFIRM[i],CONF_PHASE,specs)
            allp.append(p);stage.update(confirm=con,reason="confirm_rejected")
            if not con["passed"]:continue
            p,held=evaluate(q,src,seed,w,mw,"sealed-fiber-held"+name,[HELD[i],(HELD[i][0],HELD[i][1],29,30)],HP,specs)
            allp.append(p);stage.update(held=held,qualified=held["passed"],
                                        reason="qualified_not_written" if held["passed"] else "held_rejected")
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("native rollback")
        checks=[c for p in allp for r in p["rows"] for c in r["checks"]]
        return dict(version="AGN9C-context-sealed-v1",seed=seed,columns=columns,neurons=neurons,device=device,
            actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),actual_ticks=sum(p["ticks"] for p in allp),
            checks={k:sum(c[k] for c in checks) for k in checks[0]},
            realized_margin_slots=sum(p["predictor_slots"] for p in allp),
            max_realized_margin_error=max(p["max_realized_margin_error"] for p in allp),
            stages=stages,phase_panels=allp,rollback=True,admitted_updates=0,
            elapsed_seconds=time.perf_counter()-started)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True);p.add_argument("--columns",type=int,required=True)
    p.add_argument("--neurons",type=int,required=True);p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("actual CUDA missing")
    with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device)
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print({k:v for k,v in r.items() if k not in ("stages","phase_panels")},flush=True)
