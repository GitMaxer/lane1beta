"""Prospective native phase availability / saturation amplitude ladder.

No production modifications, no native semantic or target-token learning.
Only the existing exact-owner guarded cortical callable is wrapped. The
ladder changes actual router dose relative to the measured relay; within
every factor phase/sham/static arms use the same local norm ratio and angle.
Selection is locked from FIT/CAL availability before any HELD presentation.
"""
from __future__ import annotations
import argparse,contextlib,json,lzma,time,subprocess
from functools import wraps
from pathlib import Path
import numpy as np
import torch
import ziwago.organism.integrated as integrated
import ziwago.organism.flat as flat
from ..blue_zone_activation.benchmark import make_core
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256
from .native_chart_probe import weight_tensors,weight_changes
from .native_phasor_transport import ANGLE,SPLITS,INTEGRATED_BLOB,source_bank,pack,unpack,tensor,score,fit_ridge,predict,RIDGES,array,rng_pin
from .native_phasor_post import FLAT_BLOB,tangent,pulse_for,replay_equal,evaluate_model

SEEDS=(13611,13617)
FACTORS=(.25,.5,.75,1.,1.25)
ARMS=("AB","BA","sham_AB","sham_BA","static","base")
OP_ARMS=("rotate_AB","rotate_BA","repeat_AB","repeat_BA","rotate_sham_AB","rotate_sham_BA")
OP_SPLITS={"fit":8,"cal":4,"held":8}
LOW=.05
HIGH=.80

def key(f):return str(float(f))

def boundary_input(base,pulse,factor):
    if factor not in FACTORS:raise ValueError("unregistered amplitude factor")
    x=np.asarray(base,dtype=float)
    if x.shape!=(64,) or not np.isfinite(x).all() or np.linalg.norm(x)<=1e-12:raise ValueError("invalid actual measured base")
    return factor*(x if pulse is None else tangent(x,pulse))

@contextlib.contextmanager
def scoped_availability(core):
    owner=core.moe_cortex;original=owner.step
    had_instance="step" in vars(owner);previous=vars(owner).get("step")
    state={"armed":False,"pulse":None,"factor":1.,"calls":0,"record":None}
    @wraps(original)
    def step(x_in,*args,**kwargs):
        req(core.moe_cortex is owner,"disposable cortical owner replaced")
        if not state["armed"]:return original(x_in,*args,**kwargs)
        req(state["calls"]==0,"multiple cortical calls per actual tick")
        state["calls"]+=1
        req(kwargs.get("learn") is False,"unexpected cortical learning")
        ctx=kwargs.get("organism_context")
        req(isinstance(ctx,dict) and ctx.get("learning_enabled") is False,"unexpected physical learning")
        raw=tensor(x_in);req(raw is not None and raw.size==64 and np.isfinite(raw).all(),"missing actual relay")
        b=raw.reshape(64).astype(float);norm=float(np.linalg.norm(b))
        f=state["factor"];pulse=state["pulse"]
        y=boundary_input(b,pulse,f);sent=torch.as_tensor(y.reshape(raw.shape),dtype=x_in.dtype,device=x_in.device)
        sent_np=tensor(sent).reshape(64)
        out=original(sent,*args,**kwargs)
        fs=tuple(getattr(out,"zone_event_frames",()));req(len(fs)==1,"one real cortical event frame expected")
        actual=tensor(fs[0].router_input);req(actual is not None and actual.size==64,"missing authoritative router input")
        actual=actual.reshape(64)
        req(np.array_equal(actual,sent_np),"actual router input differs from scoped request")
        norm2=float(np.linalg.norm(actual.astype(float)))
        angle=float(np.arccos(np.clip(b@actual.astype(float)/max(norm*norm2,1e-300),-1,1)))
        req(abs(norm2-f*norm)<=max(1e-8,2e-7*f*norm),"actual boundary dose mismatch")
        req(abs(angle-(ANGLE if pulse is not None else 0.))<2e-6,"actual boundary angle mismatch")
        state["record"]={"relay":pack(raw.reshape(64)),"router":pack(actual),"relay_norm":norm,"router_norm":norm2,
                         "actual_angle":angle,"factor":f,"exact_router_pin":True,
                         "pulse":None if pulse is None else pack(pulse)}
        return out
    owner.step=step
    try:yield state
    finally:
        if had_instance:owner.step=previous
        else:delattr(owner,"step")

def pulse(row,arm,t,shift=0):
    if arm=="base":return None
    return pulse_for(row,"post_"+arm,(t+shift)%4)

def run_window(core,row,arm,factor,state,on_commit=None,shift=0):
    out=[]
    for t in range(4):
        x=np.asarray(row["anchor"],dtype=np.float32)
        state.update(armed=True,pulse=pulse(row,arm,t,shift),factor=factor,calls=0,record=None)
        before=int(core.chemistry.tick);c0=int(core.moe_cortex.global_clock_tick)
        try:
            t0=time.perf_counter_ns()
            v=core._single_tick_cortical_step(torch.as_tensor(x,dtype=torch.float32),hippocampal_learning_override=False)
            ns=time.perf_counter_ns()-t0
        finally:state["armed"]=False
        req(int(core.chemistry.tick)==before+1 and int(core.moe_cortex.global_clock_tick)==c0+1,"not exactly one actual committed tick")
        if on_commit is not None:on_commit(dict(arm=arm,factor=factor,shift=shift,t=t,physical_tick=before+1,cortical_tick=c0+1,hook_calls=state["calls"]))
        req(state["calls"]==1 and state["record"] is not None,"scoped cortical hook not invoked")
        zs=tensor(v.zone_spikes);co=tensor(v.combined_spikes);me=tensor(v.mesh_activity)
        req(zs is not None and co is not None and me is not None and all(np.isfinite(u).all() for u in (zs,co,me)),"incomplete measured physical signal")
        out.append(dict(t=t,physical_tick=before+1,cortical_tick=c0+1,input=pack(x),latency_ns=ns,
                        spikes=pack(zs),spike_count=float(zs.sum()),neuron_count=int(zs.size),combined=pack(co),mesh=pack(me),
                        atp=pack(tensor(core.chemistry.zone_atp)),ado=pack(tensor(core.chemistry.zone_ado)),**state["record"]))
    return out

def view_rows(rows,factor):
    return [dict(r,actual=r["ladder"][key(factor)]) for r in rows]

def availability(rows,factor,split):
    selected=[r for r in rows if r["split"]==split]
    paired_usable=[];paired_eventful=[];raw_counts={a:[] for a in ARMS};contrast=[]
    for r in selected:
        arms=r["ladder"][key(factor)];u=[];e=[]
        for a in ARMS:
            ratios=np.array([z["spike_count"]/z["neuron_count"] for z in arms[a]["records"]])
            raw_counts[a].append(ratios)
            u.append(int(np.count_nonzero((ratios>=LOW)&(ratios<=HIGH))))
            e.append(int(np.count_nonzero(ratios>0)))
        paired_usable.append(min(u));paired_eventful.append(min(e))
        a=np.stack([unpack(z["router"]).reshape(64) for z in arms["AB"]["records"]])
        b=np.stack([unpack(z["router"]).reshape(64) for z in arms["BA"]["records"]])
        contrast.append(float(np.linalg.norm(a-b)/max(.5*(np.linalg.norm(a)+np.linalg.norm(b)),1e-300)))
    metrics={}
    for a,v in raw_counts.items():
        x=np.asarray(v);event=x>0
        metrics[a]=dict(eventful_per_tick=event.sum(0).tolist(),usable_per_tick=((x>=LOW)&(x<=HIGH)).sum(0).tolist(),
                        saturated_per_tick=(x>HIGH).sum(0).tolist(),median_eventful_fraction=float(np.median(x[event])) if event.any() else 0.,
                        mean_eventful_bins=float(event.sum(1).mean()),mean_usable_bins=float(((x>=LOW)&(x<=HIGH)).sum(1).mean()))
    return dict(n=len(selected),paired_usable_median=float(np.median(paired_usable)),paired_usable_mean=float(np.mean(paired_usable)),
                paired_eventful_median=float(np.median(paired_eventful)),paired_eventful_mean=float(np.mean(paired_eventful)),
                contrast_median=float(np.median(contrast)),arms=metrics)

def lock_selection(rows):
    # This function refuses even the presence of held exposures before lock.
    req(not any(r.get("ladder") for r in rows if r["split"]=="held"),"HELD was presented before factor selection")
    data={key(f):{s:availability(rows,f,s) for s in ("fit","cal")} for f in FACTORS}
    def rank(f):
        a,b=(data[key(f)][s] for s in ("fit","cal"))
        qualified=min(a["paired_usable_median"],b["paired_usable_median"])>=2.
        return (int(qualified),min(a["paired_usable_median"],b["paired_usable_median"]),
                min(a["paired_usable_mean"],b["paired_usable_mean"]),
                min(a["paired_eventful_mean"],b["paired_eventful_mean"]),
                min(a["contrast_median"],b["contrast_median"]),-f)
    ordered=sorted(FACTORS,key=rank,reverse=True);chosen=ordered[0]
    a,b=(data[key(chosen)][s] for s in ("fit","cal"));qualified=rank(chosen)[0]==1
    # Fixed independent-window opportunity diagnostic only when ordinary
    # chosen window is still mostly one eventful tick, not multiple.
    event_per_tick=np.array([a["arms"][arm]["eventful_per_tick"] for arm in ("AB","BA","sham_AB","sham_BA")])+np.array([b["arms"][arm]["eventful_per_tick"] for arm in ("AB","BA","sham_AB","sham_BA")])
    event_per_tick=event_per_tick.sum(0)
    modal=int(np.argmax(event_per_tick));coverage=float(event_per_tick[modal]/max(1,4*(a["n"]+b["n"])))
    trigger=(a["paired_eventful_median"]<=1 and b["paired_eventful_median"]<=1 and coverage>=.5)
    return dict(chosen_factor=chosen,qualified_multi_bin=bool(qualified),ranking=[dict(factor=f,criteria=list(rank(f))) for f in ordered],
                fit_cal=data,opportunity_trigger=bool(trigger),opportunity_tick=modal,opportunity_coverage=coverage,
                rule="FIT/CAL only: paired min across all 6 arms; usable 5–80%, qualification median >=2 both; tie mean usable, mean eventful, normalized actual AB/BA contrast, smallest factor; HELD absent")

def native_run(seed,ids,assets,checkpoint,full_verify_every=24):
    req(subprocess.check_output(["git","hash-object",str(Path(integrated.__file__))],text=True).strip()==INTEGRATED_BLOB,"HMT14 overlay mismatch")
    req(subprocess.check_output(["git","hash-object",str(Path(flat.__file__))],text=True).strip()==FLAT_BLOB,"Flat overlay mismatch")
    c=make_core(seed,assets);start=time.monotonic()
    d=dict(seed=seed,status="preflight",integrated_blob=INTEGRATED_BLOB,flat_blob=FLAT_BLOB,arms=list(ARMS),factors=list(FACTORS),
           scope="nonplastic actual router amplitude ladder and independent-reset opportunity; no targets",
           physical_ticks=0,preflight_ticks=0,replay_ticks=0,primary_ticks=0,opportunity_ticks=0,
           rollback=dict(dynamic_verified=0,full_verified=0,dynamic_weight_audits=0,full_weight_audits=0,replay_windows=0))
    def save():d["wall_seconds"]=time.monotonic()-start;checkpoint(d)
    try:
        c.configure_online_learning(enabled=False);rows,native_hash=source_bank(seed,ids,c)
        d["rows"]=rows;d["native_sdr_hash"]=native_hash
        outside=c.export_runtime_state();outside_pin=data_sha256(outside);d["outside_initial_sha"]=outside_pin
        with c.evaluation_context(strict_content=True):
            initial=c.export_runtime_state();pin=data_sha256(initial)
            dy=c.export_language_dynamic_state(include_synapse_matrices=True);dy_pin=data_sha256(dy)
            dw=weight_tensors(dy);fw=weight_tensors(initial)
            d["rollback"].update(initial_full_sha=pin,initial_dynamic_sha=dy_pin,initial_rng_sha=rng_pin(),named_dynamic_weights=len(dw),named_full_weights=len(fw))
            nwin=0
            def restore(force_full=False):
                c.load_language_dynamic_state(dy);snap=c.export_language_dynamic_state(include_synapse_matrices=True)
                req(data_sha256(snap)==dy_pin and rng_pin()==d["rollback"]["initial_rng_sha"],"exact dynamic/RNG rollback mismatch")
                d["rollback"]["dynamic_verified"]+=1
                if force_full:
                    req(data_sha256(c.export_runtime_state())==pin,"exact periodic full runtime rollback mismatch")
                    d["rollback"]["full_verified"]+=1
            def weights(full=False):
                req(not weight_changes(dw,c.export_language_dynamic_state(include_synapse_matrices=True)),"named dynamic W changed")
                d["rollback"]["dynamic_weight_audits"]+=1
                if full:
                    req(not weight_changes(fw,c.export_runtime_state(reuse_tensors=True)),"sampled full W changed")
                    d["rollback"]["full_weight_audits"]+=1
            def account(kind):
                def callback(receipt):
                    d["physical_ticks"]+=1;d[kind+"_ticks"]+=1;d["last_commit"]=receipt
                return callback
            with scoped_availability(c) as state:
                def window(row,arm,factor,kind,shift=0,force=False):
                    nonlocal nwin
                    check=force or nwin%full_verify_every==0
                    restore(check)
                    q=run_window(c,row,arm,factor,state,account(kind),shift)
                    weights(check);nwin+=1
                    return {"records":q,"shift":shift}
                d["preflight"]=window(rows[0],"base",1.,"preflight",force=True)
                restore(True);d["status"]="running";save()
                rng=np.random.default_rng(seed+1891)
                for split in ("fit","cal","held"):
                    if split=="held":
                        d["selection"]=lock_selection(rows);save()
                    ix=[i for i,r in enumerate(rows) if r["split"]==split]
                    for i in rng.permutation(ix):
                        r=rows[int(i)];r["ladder"]={}
                        for f0 in rng.permutation(FACTORS):
                            f=float(f0);r["ladder"][key(f)]={}
                            for a0 in rng.permutation(ARMS):
                                a=str(a0);r["ladder"][key(f)][a]=window(r,a,f,"primary")
                        if int(r["source"])%4==0:save()
                    save()
                # Fixed source replays at reference factor, independent of selection.
                for split in ("fit","held"):
                    r=next(z for z in rows if z["split"]==split);q=window(r,"AB",1.,"replay",force=True)
                    req(replay_equal(q["records"],r["ladder"][key(1.)]["AB"]["records"]),"exact amplitude reference replay mismatch")
                    d["rollback"]["replay_windows"]+=1
                if d["selection"]["opportunity_trigger"]:
                    f=d["selection"]["chosen_factor"];tstar=d["selection"]["opportunity_tick"]
                    d["opportunity_protocol"]=dict(factor=f,tstar=tstar,arms=list(OP_ARMS),source_limits=OP_SPLITS,
                        scope="four independent exact-reset windows, 16 ticks/arm/source; rotate slots vs repeated same slot; never single-window acquisition")
                    for r in rows:
                        if r["source"]>=OP_SPLITS[r["split"]]:continue
                        r["opportunity"]={}
                        for a0 in rng.permutation(OP_ARMS):
                            a=str(a0);r["opportunity"][a]=[]
                            label=a.removeprefix("rotate_").removeprefix("repeat_")
                            for slot in range(4):
                                shift=slot if a.startswith("rotate_") else 0
                                q=window(r,label,f,"opportunity",shift)
                                q["target_original_bin"]=(tstar+slot)%4
                                q["actual_presented_bin"]=(tstar+shift)%4
                                r["opportunity"][a].append(q)
                        if int(r["source"])%4==0:save()
                restore(True)
                req(d["primary_ticks"]==len(rows)*len(FACTORS)*len(ARMS)*4,"primary tick cardinality")
        req(data_sha256(c.export_runtime_state())==outside_pin,"outside full evaluation rollback mismatch")
        d["rollback"]["outside_exact"]=True;d["status"]="complete";save();return d
    except BaseException as e:
        d.update(status="refused",error=type(e).__name__+": "+str(e));save();raise
    finally:c.close()

def opportunity_matrix(rows,arms,labels,signal,split,tstar):
    X=[];Y=[]
    for r in rows:
        if r["split"]!=split or "opportunity" not in r:continue
        for arm,label in zip(arms,labels):
            records=r["opportunity"][arm]
            by=sorted(records,key=lambda q:q["target_original_bin"])
            req(len(by)==4,"incomplete independent slot windows")
            X.extend([unpack(q["records"][tstar][signal]).reshape(-1) for q in by])
            Y.extend(np.asarray(r["schedules"][label]))
    return np.stack(X),np.stack(Y)

def opportunity_eval(rows,signal,arms,labels,sets,tstar):
    x,y=opportunity_matrix(rows,arms,labels,signal,"fit",tstar);xc,yc=opportunity_matrix(rows,arms,labels,signal,"cal",tstar)
    lam=max(RIDGES,key=lambda l:(score(yc,predict(fit_ridge(x,y,l),xc))["correct_events"],l))
    m=fit_ridge(x,y,lam);out=dict(lam=lam,fit=score(y,predict(m,x)),cal=score(yc,predict(m,xc)))
    for k,(a,b) in sets.items():
        xh,yh=opportunity_matrix(rows,a,b,signal,"held",tstar)
        out[k]=score(yh,predict(m,xh));out[k]["fit_prior"]=score(yh,np.broadcast_to(y.mean(0),yh.shape))
    return out

def analyze(d):
    rows=d["rows"];out={"factor_metrics":{},"readout":{},"distinction":{}}
    true=("AB","BA");sham=("sham_AB","sham_BA")
    sets={"matched":(true,true),"opposite":(true,("BA","AB")),"sham_as_true":(sham,true),
          "static_as_true":(("static","static"),true),"base_as_true":(("base","base"),true)}
    for f in FACTORS:
        k=key(f);v=view_rows(rows,f)
        out["factor_metrics"][k]={s:availability(rows,f,s) for s in ("fit","cal","held")}
        out["factor_metrics"][k]["max_norm_ratio_error"]=max(abs(z["router_norm"]-f*z["relay_norm"]) for r in v for a in ARMS for z in r["actual"][a]["records"])
        out["factor_metrics"][k]["max_angle_error"]=max(abs(z["actual_angle"]-ANGLE) for r in v for a in ARMS if a!="base" for z in r["actual"][a]["records"])
        out["factor_metrics"][k]["chemistry"]={c:{p:dict(distinct=sum(not np.array_equal(unpack(r["actual"][aa]["records"][-1][c]),unpack(r["actual"][bb]["records"][-1][c])) for r in v),
                            median_l1=float(np.median([np.abs(unpack(r["actual"][aa]["records"][-1][c])-unpack(r["actual"][bb]["records"][-1][c])).sum() for r in v]))) for p,(aa,bb) in {"true":true,"sham":sham}.items()} for c in ("atp","ado")}
        out["readout"][k]={};out["distinction"][k]={}
        for sig in ("spikes","mesh","combined"):
            out["readout"][k][sig]={};out["distinction"][k][sig]={}
            for p,(aa,bb) in {"true":true,"sham":sham}.items():
                alln=heldn=0;dist=[]
                for r in v:
                    x,y=array(r,aa,sig),array(r,bb,sig);dist.append(float(np.sum(np.abs(x-y))))
                    alln+=int(dist[-1]>1e-8);heldn+=int(r["split"]=="held" and dist[-1]>1e-8)
                out["distinction"][k][sig][p]=dict(all=alln,held=heldn,median_l1=float(np.median(dist)))
            for mode in ("tick","trajectory","pool","final"):
                out["readout"][k][sig][mode]=dict(true=evaluate_model(v,sig,mode,true,true,sets),
                    sham_own=evaluate_model(v,sig,mode,sham,sham,{"actual":(sham,sham)}))
    if d["selection"]["opportunity_trigger"]:
        tstar=d["selection"]["opportunity_tick"]
        rotate=("rotate_AB","rotate_BA");repeat=("repeat_AB","repeat_BA");rot_sham=("rotate_sham_AB","rotate_sham_BA")
        sets={"rotate":(rotate,true),"repeat":(repeat,true),"opposite":(rotate,("BA","AB")),"sham_as_true":(rot_sham,true)}
        out["opportunity"]={}
        for sig in ("spikes","mesh","combined"):
            out["opportunity"][sig]=dict(
                rotated=opportunity_eval(rows,sig,rotate,true,sets,tstar),
                repeated=opportunity_eval(rows,sig,repeat,true,sets,tstar),
                sham_own=opportunity_eval(rows,sig,rot_sham,sham,{"actual":(rot_sham,sham)},tstar))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS));p.add_argument("--full-verify-every",type=int,default=24)
    p.add_argument("--reanalyze",type=Path);a=p.parse_args()
    if a.reanalyze:
        d=json.loads(lzma.open(a.reanalyze).read());a.out.write_text(json.dumps([dict(seed=r["seed"],selection=r["selection"],analysis=analyze(r),physical_ticks=r["physical_ticks"]) for r in d],indent=2,allow_nan=False));return
    req(a.full_verify_every>=1,"invalid verification cadence")
    all_ids=np.arange(32,50256)
    old=np.random.default_rng(134000).choice(all_ids,size=264,replace=False)
    allowed=all_ids[~np.isin(all_ids,old)]
    previous=np.random.default_rng(135000).choice(allowed,size=264,replace=False)
    allowed=allowed[~np.isin(allowed,previous)]
    ids=np.random.default_rng(136000).choice(allowed,size=len(a.seeds)*sum(n for _,n in SPLITS)*3,replace=False).reshape(len(a.seeds),-1)
    results=[]
    def save(current):
        v=results+[current];tmp=a.out.with_suffix(".tmp")
        tmp.write_bytes(lzma.compress(json.dumps(v,separators=(",",":"),allow_nan=False).encode(),preset=3));tmp.replace(a.out)
    for seed,bank in zip(a.seeds,ids):
        r=native_run(seed,bank,a.assets,save,a.full_verify_every)
        r["analysis"]=analyze(r);save(r);results.append(r)
        print(seed,r["primary_ticks"],r["opportunity_ticks"],r["physical_ticks"],r["selection"]["chosen_factor"],r["selection"]["qualified_multi_bin"],flush=True)
if __name__=="__main__":main()
