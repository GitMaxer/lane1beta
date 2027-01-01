"""Small prospective native causal pilot: comparator threshold vs tonic input.

Actual disposable cortical pyr.step guarded callable only; change existing
vth_shift or i_ext independently, never theta/refractory owner state.
Stock 8/12 tick natural repeated phase cycles vs equal-budget reset windows.
No teacher/token/native learning. Fit/CAL availability locks treatment
before HELD; no requalification from held decoding.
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
from .native_phasor_post import FLAT_BLOB,replay_equal,evaluate_model
from .native_phasor_availability import ARMS,availability,scoped_availability,run_window,LOW,HIGH

SEEDS=(13711,13717)
PILOT_SPLITS={"fit":6,"cal":3,"held":6}
NATURAL_SPLITS={"fit":2,"cal":2,"held":2}
CONDITIONS=("stock","threshold_0.5","threshold_1.0","threshold_1.5","tonic_0.5","tonic_0.75")
DURATIONS=(8,12)

def parameters(condition):
    if condition not in CONDITIONS:raise ValueError("unregistered causal condition")
    return (float(condition.split("_")[1]),1.) if condition.startswith("threshold") else (0.,float(condition.split("_")[1])) if condition.startswith("tonic") else (0.,1.)

def packed(x):
    a=tensor(x)
    return pack(a) if a is not None else None

@contextlib.contextmanager
def scoped_causal_pyr(core):
    state={"armed":False,"condition":"stock","rows":[]}
    patched=[]
    for z,col in enumerate(core.moe_cortex.columns):
        pool=col.pyr;original=pool.step;had="step" in vars(pool);previous=vars(pool).get("step")
        def make(pool,original,zone):
            @wraps(original)
            def step(*args,**kwargs):
                if not state["armed"]:return original(*args,**kwargs)
                req(core.moe_cortex.columns[zone].pyr is pool,"pyramidal owner changed")
                delta,factor=parameters(state["condition"]);kw=dict(kwargs);a=list(args)
                original_shift=float(kw.get("vth_shift",0.))
                original_current=a[3] if len(a)>3 else kw.get("i_ext")
                req(isinstance(original_current,torch.Tensor) and torch.isfinite(original_current).all(),"actual tonic tensor unavailable")
                before_current=tensor(original_current)
                # Independent existing call arguments only. No state changes.
                kw["vth_shift"]=original_shift-delta
                current=original_current if factor==1. else original_current*factor
                if len(a)>3:a[3]=current
                else:kw["i_ext"]=current
                pre_refr=tensor(pool.refr);pre_energy=tensor(pool.energy);pre_ado=tensor(pool.ado_i)
                basal=tensor(a[0] if a else kw.get("g_ampa"))
                kw["capture_refractory_dwell"]=True
                out=original(*a,**kw)
                dwell=getattr(out,"refractory_dwell_summary",None)
                req(isinstance(dwell,dict) and dwell.get("valid") is True,"missing actual valid comparator summary")
                vs=packed(out.v_s_pre_reset);theta=packed(out.theta_eff);s=packed(out.s)
                req(vs is not None and theta is not None and s is not None,"missing actual comparator arrays")
                mar=unpack(vs)-unpack(theta)
                state["rows"].append(dict(zone=zone,tick=int(core.chemistry.tick),condition=state["condition"],
                    vth_shift_original=original_shift,vth_shift_applied=kw["vth_shift"],i_ext_original=pack(before_current),
                    i_ext_applied=pack(tensor(current)),basal=pack(basal),pre_refr=pack(pre_refr),pre_energy=pack(pre_energy),pre_ado=pack(pre_ado),
                    v_s_pre_reset=vs,theta_eff=theta,margin=pack(mar),spikes=s,dwell=dwell))
                return out
            return step
        pool.step=make(pool,original,z);patched.append((pool,had,previous))
    try:yield state
    finally:
        for pool,had,previous in reversed(patched):
            if had:pool.step=previous
            else:delattr(pool,"step")

def lock_selection(rows):
    req(not any(r.get("causal") for r in rows if r["split"]=="held"),"HELD was presented before condition lock")
    data={}
    for c in CONDITIONS:
        v=[dict(r,ladder={"1.0":r["causal"][c]}) if r["split"]!="held" else r for r in rows]
        data[c]={s:availability(v,1.,s) for s in ("fit","cal")}
    def rank(c):
        a,b=(data[c][s] for s in ("fit","cal"));qualified=min(a["paired_usable_median"],b["paired_usable_median"])>=2.
        return (int(qualified),min(a["paired_usable_median"],b["paired_usable_median"]),
                min(a["paired_usable_mean"],b["paired_usable_mean"]),min(a["paired_eventful_mean"],b["paired_eventful_mean"]),
                min(a["contrast_median"],b["contrast_median"]),-CONDITIONS.index(c))
    ordered=sorted(CONDITIONS,key=rank,reverse=True);chosen=ordered[0]
    return dict(chosen=chosen,qualified=bool(rank(chosen)[0]),fit_cal=data,ranking=[dict(condition=c,criteria=list(rank(c))) for c in ordered],
                rule="FIT/CAL only: min across 6 arms, usable5–80%, qualification median>=2 both; tie mean usable/eventful/normalized router contrast, earlier preregistered condition")

def run_owner(seed,ids,assets,checkpoint,full_verify_every=24):
    req(subprocess.check_output(["git","hash-object",str(Path(integrated.__file__))],text=True).strip()==INTEGRATED_BLOB,"HMT14 overlay mismatch")
    req(subprocess.check_output(["git","hash-object",str(Path(flat.__file__))],text=True).strip()==FLAT_BLOB,"Flat overlay mismatch")
    c=make_core(seed,assets);start=time.monotonic()
    d=dict(seed=seed,status="preflight",integrated_blob=INTEGRATED_BLOB,flat_blob=FLAT_BLOB,conditions=list(CONDITIONS),arms=list(ARMS),
           scope="prospective nonplastic comparator/tonic call intervention and natural time availability",
           physical_ticks=0,primary_ticks=0,preflight_ticks=0,replay_ticks=0,natural_ticks=0,
           rollback=dict(dynamic_verified=0,full_verified=0,dynamic_weight_audits=0,full_weight_audits=0,replay_windows=0))
    def save():d["wall_seconds"]=time.monotonic()-start;checkpoint(d)
    try:
        c.configure_online_learning(enabled=False);full,h=source_bank(seed,ids,c)
        rows=[r for r in full if r["source"]<PILOT_SPLITS[r["split"]]]
        d["rows"]=rows;d["native_sdr_full_bank_hash"]=h;d["selected_source_ids"]=[t for r in rows for t in r["tokens"]]
        outside=data_sha256(c.export_runtime_state());d["outside_initial_sha"]=outside
        with c.evaluation_context(strict_content=True):
            initial=c.export_runtime_state();pin=data_sha256(initial)
            dy=c.export_language_dynamic_state(include_synapse_matrices=True);dy_pin=data_sha256(dy)
            dw=weight_tensors(dy);fw=weight_tensors(initial)
            d["rollback"].update(initial_full_sha=pin,initial_dynamic_sha=dy_pin,initial_rng_sha=rng_pin(),named_dynamic_weights=len(dw),named_full_weights=len(fw))
            nwin=0
            def restore(force_full=False):
                c.load_language_dynamic_state(dy)
                req(data_sha256(c.export_language_dynamic_state(include_synapse_matrices=True))==dy_pin and rng_pin()==d["rollback"]["initial_rng_sha"],"exact dynamic/RNG rollback mismatch")
                d["rollback"]["dynamic_verified"]+=1
                if force_full:
                    req(data_sha256(c.export_runtime_state())==pin,"exact periodic full runtime rollback mismatch");d["rollback"]["full_verified"]+=1
            def weights(full=False):
                req(not weight_changes(dw,c.export_language_dynamic_state(include_synapse_matrices=True)),"named dynamic W changed");d["rollback"]["dynamic_weight_audits"]+=1
                if full:
                    req(not weight_changes(fw,c.export_runtime_state(reuse_tensors=True)),"sampled full W changed");d["rollback"]["full_weight_audits"]+=1
            def account(kind):
                def callback(receipt):
                    d["physical_ticks"]+=1;d[kind+"_ticks"]+=1;d["last_commit"]=receipt
                return callback
            with scoped_availability(c) as state,scoped_causal_pyr(c) as obs:
                def segment(row,arm,condition,kind,reset=True,force=False):
                    nonlocal nwin
                    check=force or nwin%full_verify_every==0
                    if reset:restore(check)
                    obs.update(armed=True,condition=condition,rows=[])
                    try:q=run_window(c,row,arm,1.,state,account(kind))
                    finally:obs["armed"]=False
                    # Actual cortical pyr output verified against actual zones.
                    for r in obs["rows"]:
                        actual=next(z for z in q if z["physical_tick"]==r["tick"])
                        req(np.array_equal(unpack(actual["spikes"])[r["zone"]].reshape(-1),unpack(r["spikes"]).reshape(-1)),"actual pyramidal/zone spike mismatch")
                    req({r["tick"] for r in obs["rows"]}=={z["physical_tick"] for z in q},"missing actual pyramidal tick")
                    weights(check);nwin+=1
                    return dict(records=q,pools=obs["rows"],condition=condition,reset_before=reset)
                d["preflight"]=segment(rows[0],"base","stock","preflight",force=True)
                restore(True);d["status"]="running";save()
                rng=np.random.default_rng(seed+1891)
                for split in ("fit","cal","held"):
                    if split=="held":d["selection"]=lock_selection(rows);save()
                    ix=[i for i,r in enumerate(rows) if r["split"]==split]
                    for i in rng.permutation(ix):
                        r=rows[int(i)];r["causal"]={}
                        for c0 in rng.permutation(CONDITIONS):
                            condition=str(c0);r["causal"][condition]={}
                            for a0 in rng.permutation(ARMS):
                                a=str(a0);r["causal"][condition][a]=segment(r,a,condition,"primary")
                        save()
                # Fixed parity on stock and threshold1.0 AB, first FIT/HELD.
                for split in ("fit","held"):
                    r=next(z for z in rows if z["split"]==split)
                    for condition in ("stock","threshold_1.0"):
                        q=segment(r,"AB",condition,"replay",force=True)
                        first=r["causal"][condition]["AB"]
                        req(replay_equal(q["records"],first["records"]),"exact causal pilot replay mismatch")
                        req(q["pools"]==first["pools"],"exact causal comparator replay mismatch")
                        d["rollback"]["replay_windows"]+=1
                # Predeclared natural stock cycles. No intervention beyond
                # existing phase direction, no refractory bypass.
                for r in rows:
                    if r["source"]>=NATURAL_SPLITS[r["split"]]:continue
                    r["natural"]={}
                    for dur in DURATIONS:
                        r["natural"][str(dur)]={}
                        for mode0 in rng.permutation(("continuous","reset")):
                            mode=str(mode0);r["natural"][str(dur)][mode]={}
                            for a0 in rng.permutation(ARMS):
                                a=str(a0);segments=[]
                                for j in range(dur//4):
                                    segments.append(segment(r,a,"stock","natural",reset=(mode=="reset" or j==0)))
                                r["natural"][str(dur)][mode][a]=segments
                    save()
                restore(True)
                req(d["primary_ticks"]==len(rows)*len(CONDITIONS)*len(ARMS)*4,"primary tick cardinality")
        req(data_sha256(c.export_runtime_state())==outside,"outside exact rollback mismatch")
        d["rollback"]["outside_exact"]=True;d["status"]="complete";save();return d
    except BaseException as e:
        d.update(status="refused",error=type(e).__name__+": "+str(e));save();raise
    finally:c.close()

def primary_metrics(rows,c):
    v=[dict(r,actual=r["causal"][c],ladder={"1.0":r["causal"][c]}) for r in rows]
    metrics={s:availability(v,1.,s) for s in ("fit","cal","held")}
    true=("AB","BA");sham=("sham_AB","sham_BA")
    sets={"matched":(true,true),"opposite":(true,("BA","AB")),"sham_as_true":(sham,true),
          "static_as_true":(("static","static"),true),"base_as_true":(("base","base"),true)}
    metrics["readout"]={}
    for signal in ("spikes","mesh","combined"):
        metrics["readout"][signal]={}
        for mode in ("tick","trajectory","pool","final"):
            metrics["readout"][signal][mode]=dict(true=evaluate_model(v,signal,mode,true,true,sets),
                sham_own=evaluate_model(v,signal,mode,sham,sham,{"actual":(sham,sham)}))
    comparator={}
    for t in range(1,5):
        pools=[p for r in rows for a in ARMS for p in r["causal"][c][a]["pools"] if p["tick"]==t]
        dw=[p["dwell"] for p in pools]
        margins=np.concatenate([unpack(p["margin"]).reshape(-1) for p in pools])
        comparator[str(t)]=dict(cells=sum(z["cell_count"] for z in dw),supra=sum(z["supra_count"] for z in dw),
             refractory_blocked=sum(z["refractory_blocked_supra_count"] for z in dw),expiring=sum(z["refractory_expiring_supra_count"] for z in dw),
             metabolic_blocked=sum(z["metabolic_blocked_supra_count"] for z in dw),emitted=sum(z["emitted_supra_count"] for z in dw),
             margin_median=float(np.median(margins)),margin_p05=float(np.percentile(margins,5)),margin_p95=float(np.percentile(margins,95)),
             actual_shift_delta_min=min(p["vth_shift_applied"]-p["vth_shift_original"] for p in pools),
             actual_shift_delta_max=max(p["vth_shift_applied"]-p["vth_shift_original"] for p in pools),
             actual_tonic_min=min(float(unpack(p["i_ext_applied"]).min()) for p in pools),
             actual_tonic_max=max(float(unpack(p["i_ext_applied"]).max()) for p in pools))
    metrics["comparator"]=comparator
    return metrics

def natural_matrix(rows,dur,mode,arms,labels,signal,split):
    X=[];Y=[]
    for r in rows:
        if r["split"]!=split or "natural" not in r:continue
        for arm,label in zip(arms,labels):
            records=[q for seg in r["natural"][str(dur)][mode][arm] for q in seg["records"]]
            X.extend([unpack(q[signal]).reshape(-1) for q in records]);Y.extend(np.tile(np.asarray(r["schedules"][label]),(dur//4,1)))
    return np.stack(X),np.stack(Y)

def natural_eval(rows,dur,mode,signal):
    true=("AB","BA");sham=("sham_AB","sham_BA")
    x,y=natural_matrix(rows,dur,mode,true,true,signal,"fit");xc,yc=natural_matrix(rows,dur,mode,true,true,signal,"cal")
    lam=max(RIDGES,key=lambda l:(score(yc,predict(fit_ridge(x,y,l),xc))["correct_events"],l))
    m=fit_ridge(x,y,lam);out={"lam":lam}
    for name,(m0,arms,labels) in {"matched":(mode,true,true),"other_exposure":("reset" if mode=="continuous" else "continuous",true,true),
                                  "opposite":(mode,true,("BA","AB")),"sham_as_true":(mode,sham,true),
                                  "static_as_true":(mode,("static","static"),true),"base_as_true":(mode,("base","base"),true)}.items():
        xh,yh=natural_matrix(rows,dur,m0,arms,labels,signal,"held");out[name]=score(yh,predict(m,xh));out[name]["fit_prior"]=score(yh,np.broadcast_to(y.mean(0),yh.shape))
    return out

def analyze(d):
    rows=d["rows"];out={"primary":{c:primary_metrics(rows,c) for c in CONDITIONS},"natural":{}}
    for dur in DURATIONS:
        z={}
        for mode in ("continuous","reset"):
            summaries={}
            for arm in ARMS:
                counts=[];unique_bins=[];usable_bins=[]
                for r in rows:
                    if "natural" not in r:continue
                    rec=[q for seg in r["natural"][str(dur)][mode][arm] for q in seg["records"]]
                    ratios=np.array([q["spike_count"]/q["neuron_count"] for q in rec]);counts.append(ratios)
                    unique_bins.append(len(set(np.flatnonzero(ratios>0)%4)));usable_bins.append(len(set(np.flatnonzero((ratios>=LOW)&(ratios<=HIGH))%4)))
                a=np.stack(counts)
                summaries[arm]=dict(eventful_per_position=(a>0).sum(0).tolist(),usable_per_position=((a>=LOW)&(a<=HIGH)).sum(0).tolist(),
                                    mean_eventful=float((a>0).sum(1).mean()),mean_usable=float(((a>=LOW)&(a<=HIGH)).sum(1).mean()),
                                    mean_unique_phase_bins=float(np.mean(unique_bins)),mean_unique_usable_bins=float(np.mean(usable_bins)))
            z[mode]=dict(arms=summaries,readout={s:natural_eval(rows,dur,mode,s) for s in ("spikes","mesh","combined")})
        out["natural"][str(dur)]=z
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS));p.add_argument("--full-verify-every",type=int,default=24)
    a=p.parse_args()
    allowed=np.arange(32,50256)
    for s in (134000,135000,136000):
        old=np.random.default_rng(s).choice(allowed,size=264,replace=False);allowed=allowed[~np.isin(allowed,old)]
    ids=np.random.default_rng(137000).choice(allowed,size=len(a.seeds)*sum(n for _,n in SPLITS)*3,replace=False).reshape(len(a.seeds),-1)
    results=[]
    def save(current):
        v=results+[current];tmp=a.out.with_suffix(".tmp")
        tmp.write_bytes(lzma.compress(json.dumps(v,separators=(",",":"),allow_nan=False).encode(),preset=3));tmp.replace(a.out)
    for seed,bank in zip(a.seeds,ids):
        r=run_owner(seed,bank,a.assets,save,a.full_verify_every);r["analysis"]=analyze(r);save(r);results.append(r)
        print(seed,r["primary_ticks"],r["natural_ticks"],r["physical_ticks"],r["selection"]["chosen"],r["selection"]["qualified"],flush=True)
if __name__=="__main__":main()
