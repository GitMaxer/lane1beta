"""Offline externally conditioned response twin of the actual chemistry owner.

The analytical twin uses known reduced physiology equations, not learned
weights or a replacement for the living owner. Empirical fit never sees
held-out episode families. Actual next-tick load is measured conditioning.
"""
import argparse
import json
import math
import random
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256

BASELINE="24a8da7dc5c1f48e0d96cada9fd6a4a10f3091ee"
SCALARS=("pressure","vlpo","ox","da","da_phasic","ne","ach","ht","cort","ecb","no")
CHANNELS=("atp0","atp1","ado0","ado1",*SCALARS)
# Fixed public model units, not test-fitted normalization.
SCALE=np.array([1.]*4+[1.,1.,1.,2.,2.,2.,2.,2.,2.,1.2,1.],dtype=np.float64)
CASES=(
    ("train-a", "train",101,"awake",.15,[.25,0.,0.,0.,.2,0.]),
    ("train-b", "train",127,"awake",.55,[0.,.4,0.,0.,0.,.2]),
    ("train-c", "train",173,"awake",.8,[.6,0.,0.,.2,0.,0.]),
    ("train-n1","train",191,"nrem",.3,[0.,0.,.4,0.,0.,0.]),
    ("train-n2","train",211,"nrem",.7,[.3,0.,0.,0.,0.,.2]),
    ("test-interp","test",127,"awake",.45,[0.,.3,0.,0.,.1,0.]),
    ("test-a","test",313,"awake",1.3,[-.5,0.,0.,-.8,0.,0.]),
    ("test-b","test",419,"awake",.07,[-.4,0.,.65,0.,0.,-.35]),
    ("test-n","test",521,"nrem",1.8,[-.6,0.,0.,0.,.7,0.]),
    ("test-rem","test",617,"rem",.35,[-.5,0.,0.,.4,0.,0.]),
    ("test-switch","test",733,"boundary",.9,[-.7,0.,0.,0.,.2,0.]),
)


def state(body):
    return dict(atp=body.zone_atp.tolist(),ado=body.zone_ado.tolist(),
                **{name:float(body.process_s if name=="pressure" else body.vlpo if name=="vlpo"
                               else getattr(body.s,name)) for name in SCALARS},
                phase=body.phase,tick=body.tick,time_ms=body.time_ms,
                phase_elapsed_ms=body.phase_elapsed_ms)


def vector(s):
    return np.array([*s["atp"],*s["ado"],*(s[k] for k in SCALARS)],dtype=np.float64)


def configure(seed,phase):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    c=tiny_core()
    c.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1,
                                dual_hippocampus_enabled=False))
    c.learning_enabled=False
    rng=np.random.default_rng(seed)
    b=c.chemistry
    b.zone_atp[:]=torch.tensor(rng.uniform(.82,.99,2),dtype=torch.float64)
    b.zone_ado[:]=torch.tensor(rng.uniform(.01,.12,2),dtype=torch.float64)
    b.process_s=float(rng.uniform(.02,.14))
    if phase!="awake":
        b.request_sleep()
    if phase in ("rem","boundary"):
        if phase=="rem":
            b.advance(torch.zeros(2,dtype=torch.float64),dt_ms=b.physiology_cfg.nrem_min_ms)
            assert b.phase=="rem"
        else:
            # Explicit counterfactual initial dwell, physical transition is real.
            b.phase_elapsed_ms=b.physiology_cfg.nrem_min_ms-.25
    return c


def collect(case,verify=False):
    name,split,seed,phase,amplitude,rewards=case
    c=configure(seed,phase)
    # Interpolation control reuses an exact *initial* seed but different
    # cue sequence/amplitude/reward trajectory. Other tests have unseen seeds.
    g=torch.Generator().manual_seed(seed+(1707 if name=="test-interp" else 7))
    cues=[torch.randn(64,generator=g)*amplitude*(.55+(.25*i%1.)) for i in range(len(rewards))]
    anchor=c.life.export_tick_snapshot(c)
    anchor_sha=data_sha256(anchor)
    real=type(c.chemistry).advance
    records=[]
    owner_calls=[]
    def wrapper(body,load,*args,**kwargs):
        pre=state(body)
        output=real(body,load,*args,**kwargs)
        owner_calls.append(dict(after_reward=pre,raw_after=state(body),
                                inputs=deepcopy(body.last_inputs),
                                advance_raw_gate=output["f_mod"],
                                phase_events=deepcopy(body.phase_events)))
        return output
    def arm(observe):
        digests=[]
        for i,(rpe,cue) in enumerate(zip(rewards,cues)):
            pre=state(c.chemistry)
            if rpe!=0.:
                c.chemistry.reward(rpe)
            if observe:
                with patch.object(type(c.chemistry),"advance",wrapper):
                    out=c.life.tick(c,cue,route_lock_ids=[0,1])
                cap=owner_calls[-1]
                row=dict(episode=name,split=split,index=i,seed=seed,
                         nominal_condition=phase,stimulus_amplitude=amplitude,rpe=rpe,
                         pre=pre,**cap,full_post=state(c.chemistry),
                         active=list(out.active_expert_ids),
                         intero_drive=float(c.life._last_intero.allostatic_drive),
                         intero_threshold=c.life.cfg.intero_allostatic_threshold,
                         intero_gain=c.life.cfg.intero_sleep_gain,
                         frame_chemistry=dict(tick=out.zone_event_frames[0].chemistry.tick_id,
                             phase=out.zone_event_frames[0].chemistry.phase,
                             raw_vs_effective=deepcopy(out.zone_event_frames[0].chemistry.global_state)))
                assert cap["raw_after"]["tick"]==c.chemistry.tick
                assert cap["raw_after"]["tick"]==out.zone_event_frames[0].tick_id
                assert cap["raw_after"]["phase"]==out.zone_event_frames[0].chemistry.phase
                records.append(row)
            else:
                out=c.life.tick(c,cue,route_lock_ids=[0,1])
            digests.append((data_sha256(c.life.export_tick_snapshot(c)),data_sha256(out.zone_event_frames[0].chemistry.zone_state)))
        return digests
    observed=arm(True)
    plain=None
    if verify:
        c.life.restore_tick_snapshot(c,anchor)
        assert data_sha256(c.life.export_tick_snapshot(c))==anchor_sha
        plain=arm(False)
        assert observed==plain
    return dict(name=name,split=split,seed=seed,condition=phase,observed_matches_plain=verify,
                p=asdict(c.chemistry.physiology_cfg),cfg=asdict(c.chemistry.cfg),
                anchor_sha=anchor_sha,observed_hashes=observed,plain_hashes=plain,records=records)


def admissible(s,row,p,cfg):
    dt=row["inputs"]["dt_ms"]
    # Fixed-phase one-step model, conservative pre-state-only guard.
    if dt!=1. or dt>p["integration_step_ms"]:return False
    try:
        v=vector(s)
    except (ValueError,TypeError,KeyError):
        return False
    if v.shape!=(len(CHANNELS),) or not np.isfinite(v).all():return False
    if (type(s["tick"]) is not int or s["tick"]<0 or
            not all(math.isfinite(s[k]) and s[k]>=0 for k in ("time_ms","phase_elapsed_ms"))):
        return False
    if not ((v[:4]>=0.).all() and (v[:4]<=1.).all()):return False
    if any(not 0.<=s[k]<=1. for k in ("pressure","vlpo","ox")):return False
    if any(not 0.<=s[k]<=2. for k in ("da","ne","ach","ht","cort")):return False
    if not (-p["phasic_limit"]<=s["da_phasic"]<=p["phasic_limit"] and 0.<=s["ecb"]<=1.2 and s["no"]>=0.):return False
    d=row["inputs"];loads=np.asarray(d["effective_load"],dtype=np.float64)
    if (loads.shape!=(2,) or not np.isfinite(loads).all() or (loads<0.).any()
            or (loads>1e3).any() or any(not math.isfinite(d[k]) or d[k]<0.
                       for k in ("ca_mean","novelty","attention","stress","drive"))
            or not math.isfinite(row["rpe"]) or not -1.<=row["rpe"]<=1.):
        return False
    if s["phase"]=="awake":
        # dS/dt <= 1/tau on physically bounded ADO/pressure; no sleep switch if below this envelope.
        return s["pressure"]+dt/p["process_s_tau_ms"] < cfg["sleep_threshold"]
    if s["phase"]=="nrem":
        return s["phase_elapsed_ms"]+dt < p["nrem_min_ms"]
    if s["phase"]=="rem":
        return s["phase_elapsed_ms"]+dt < p["rem_duration_ms"]
    return False


def reward_only(s,row,p):
    """Stronger naive baseline: exact instantaneous known reward, no dynamics."""
    rpe=row["rpe"]
    return dict(s,da_phasic=max(-p["phasic_limit"],min(p["phasic_limit"],
                s["da_phasic"]+p["phasic_reward_gain"]*rpe)),
                ht=min(2.,max(0.,s["ht"]+max(0.,-rpe)*.02)))


def flow(s,row,p,cfg):
    """Independent scalar/NumPy fixed-phase semigroup and midpoint twin."""
    if not admissible(s,row,p,cfg):return None
    d=row["inputs"];dt=d["dt_ms"];phase=s["phase"]; sleeping=phase!="awake"
    y=deepcopy(s)
    reward=reward_only(s,row,p)
    rda=reward["da_phasic"];ht=reward["ht"]
    loads=np.asarray(d["effective_load"],dtype=np.float64)
    # This is externally provided *measured* effective load, not a prediction of cortex.
    rec=(p["sleep_recovery_multiplier"] if sleeping else 1.)/p["atp_recovery_tau_ms"]
    k_atp=rec+p["atp_burn_per_ms"]*loads
    atp_eq=rec/k_atp
    y["atp"]=(atp_eq+(np.asarray(s["atp"])-atp_eq)*np.exp(-k_atp*dt)).tolist()
    clear=(p["sleep_ado_clearance_multiplier"] if sleeping else 1.)/p["ado_clearance_tau_ms"]
    prod=p["ado_production_per_ms"]*loads;k_ado=prod+clear;eq=prod/k_ado
    off=np.asarray(s["ado"])-eq
    ado_decay=np.exp(-k_ado*dt)
    y["ado"]=(eq+off*ado_decay).tolist()
    if sleeping:
        pressure=s["pressure"]*math.exp(-dt/p["process_s_sleep_tau_ms"])
    else:
        k=1./p["process_s_tau_ms"]; decay=math.exp(-k*dt)
        gap=k-k_ado
        # Stable convolution for held finite load, including coincidence.
        q=np.array([k*dt*decay if abs(g)<1e-12 else
                    k*(float(a)-decay)/g for a,g in zip(ado_decay,gap)])
        target=float(eq.mean())
        pressure=target+(s["pressure"]-target)*decay+float((off*q).mean())
    y["pressure"]=max(0.,min(1.,pressure))
    pm=.5*(s["pressure"]+y["pressure"])
    def relax(x,target,tau,t=dt):return target+(x-target)*math.exp(-t/tau)
    def switch(pressure,v,ox):
        u=p["vlpo_pressure_gain"]*(pressure-cfg["sleep_threshold"])-p["vlpo_ox_inhibition"]*ox
        vt=1./(1.+math.exp(-u))
        ot=min(1.,p["ox_baseline"]+p["ox_drive_gain"]*min(1.,d["drive"]))*math.exp(-p["ox_vlpo_inhibition"]*v)
        return vt,ot
    vt,ot=switch(s["pressure"],s["vlpo"],s["ox"])
    vm=relax(s["vlpo"],vt,p["vlpo_tau_ms"],dt*.5)
    om=relax(s["ox"],ot,p["ox_tau_ms"],dt*.5)
    vt,ot=switch(pm,vm,om)
    y["vlpo"]=relax(s["vlpo"],vt,p["vlpo_tau_ms"])
    y["ox"]=relax(s["ox"],ot,p["ox_tau_ms"])
    y["da"]=relax(s["da"],p["da_tonic_target"],cfg["da_tau_tonic"])
    y["da_phasic"]=rda*math.exp(-dt/cfg["da_tau_phasic"])
    y["ne"]=relax(s["ne"],p["ne_baseline"]+p["ne_novelty_gain"]*min(1.,d["novelty"]),cfg["ne_tau"])
    att=0. if phase=="nrem" else min(1.,d["attention"])
    a_target=(p["ach_baseline"]+p["ach_attention_gain"]*att)/(1.+(pm/p["ach_ado_half_saturation"])**2)
    y["ach"]=relax(s["ach"],a_target,p["ach_nrem_tau_ms"] if phase=="nrem" else cfg["ach_tau"])
    y["ht"]=relax(ht,p["ht_target"],cfg["ht_tau"])
    y["cort"]=relax(s["cort"],p["cort_baseline"]+p["cort_stress_gain"]*min(1.,d["stress"]),cfg["cort_tau_nongenomic"])
    ca=d["ca_mean"]/(d["ca_mean"]+p["calcium_half_saturation"])
    y["ecb"]=relax(s["ecb"],p["ecb_target_max"]*ca,cfg["ecb_tau"])
    y["no"]=relax(s["no"],p["no_target_max"]*ca,cfg["no_tau"])
    y.update(tick=s["tick"]+1,time_ms=s["time_ms"]+dt,phase_elapsed_ms=s["phase_elapsed_ms"]+dt)
    return y


def downstream(s,row):
    """Known pressure actuator driven by observed *source*, not target delta."""
    y=dict(s)
    if s["phase"]=="awake" and row["intero_drive"]>row["intero_threshold"]:
        y["pressure"]=min(1.,s["pressure"]+row["intero_gain"]*row["intero_drive"])
    return y


def gate(s,cfg):
    energy=float(np.mean(s["atp"]))
    if s["phase"]!="awake" or energy<=cfg["theta_energy"] or s["pressure"]>=cfg["sleep_threshold"]:return 0.
    cort=1. if s["cort"]<cfg["theta_stress"] else max(.1,cfg["theta_stress"]/(s["cort"]+1e-6))
    return max(0.,cfg["alpha_da"]*s["da"]+cfg["beta_ne"]*s["ne"])*max(0.,1.-cfg["kappa_ecb"]*s["ecb"])*cort*energy


def features(s,row):
    x=vector(s);d=row["inputs"];load=np.asarray(d["effective_load"])
    return np.array([*x,*load,*d["calcium_by_zone"],d["ca_mean"],d["novelty"],d["attention"],
                     d["stress"],d["drive"],row["rpe"],s["phase"]=="nrem",*x[:2]*load,*x[2:4]*load],dtype=np.float64)


def fit(train):
    if not train or any(r["split"]!="train" for r in train):
        raise ValueError("Empirical fit accepts training episodes only")
    X=np.stack([features(r["pre"],r) for r in train])
    Y=np.stack([(vector(r["raw_after"])-vector(r["pre"]))/SCALE for r in train])
    mean=X.mean(0);std=X.std(0);std=np.maximum(std,1e-8)
    z=(X-mean)/std
    # Fixed ridge penalty; unpenalized intercept. No validation/test tuning.
    z=np.column_stack([np.ones(len(z)),z])
    regular=np.eye(z.shape[1]);regular[0,0]=0.
    w=np.linalg.solve(z.T@z+regular,z.T@Y)
    return dict(mean=mean,std=std,w=w,lo=X.min(0),hi=X.max(0),phases=sorted({r["pre"]["phase"] for r in train}))


def predict_ridge(s,row,model):
    f=features(s,row);tol=1e-10
    supported=(s["phase"] in model["phases"] and np.all(f>=model["lo"]-tol) and np.all(f<=model["hi"]+tol))
    y=vector(s)+(np.r_[1.,(f-model["mean"])/model["std"]]@model["w"])*SCALE
    return y,bool(supported)


def metric(errors):
    if not errors:return None
    e=np.stack(errors)
    return dict(n=len(e),macro_scaled_rmse=float(np.sqrt(np.mean((e/SCALE)**2))),
                channel_rmse=dict(zip(CHANNELS,np.sqrt(np.mean(e**2,axis=0)).tolist())),
                max_abs=float(np.abs(e).max()))


def evaluate(episodes):
    if len({ep["name"] for ep in episodes})!=len(episodes):
        raise ValueError("Episode identity must be unique before splitting")
    train=[r for ep in episodes if ep["split"]=="train" for r in ep["records"]]
    model=fit(train);result={};pooled={}
    for ep in episodes:
        if ep["split"]!="test":continue
        p,cfg=ep["p"],ep["cfg"]
        errors={"persistence":[],"reward_aware_persistence":[],"empirical_unrestricted_diagnostic":[],"empirical_supported":[],
                "supported_persistence":[],"supported_reward_aware_persistence":[],
                "physics":[],"physics_full_post":[],"physics_post_conditioned_actuator":[],"physics_window_raw":[],
                "physics_window_conditioned_prior_actuator":[],"window_reward_only":[],"window_persistence":[]}
        abstain=0;switches=0;clock_fail=0;ridge_support=0;gate_errors=[];window=None;conditioned=None;naive_window=None;naive_reward_window=None
        for row in ep["records"]:
            pre=row["pre"];actual=row["raw_after"]
            if pre["phase"]!=actual["phase"]:switches+=1
            pred=flow(pre,row,p,cfg)
            if pred is None:
                abstain+=1;window=conditioned=naive_window=naive_reward_window=None;continue
            assert pred["phase"]==actual["phase"],(ep["name"],row["index"],pred["phase"],actual["phase"])
            clock_fail+=int((pred["tick"],pred["time_ms"],pred["phase_elapsed_ms"]) !=
                            (actual["tick"],actual["time_ms"],actual["phase_elapsed_ms"]))
            target=vector(actual)
            errors["persistence"].append(vector(pre)-target)
            errors["reward_aware_persistence"].append(vector(reward_only(pre,row,p))-target)
            emp,supported=predict_ridge(pre,row,model)
            errors["empirical_unrestricted_diagnostic"].append(emp-target)
            if supported:
                ridge_support+=1;errors["empirical_supported"].append(emp-target)
                errors["supported_persistence"].append(vector(pre)-target)
                errors["supported_reward_aware_persistence"].append(vector(reward_only(pre,row,p))-target)
            errors["physics"].append(vector(pred)-target)
            errors["physics_full_post"].append(vector(pred)-vector(row["full_post"]))
            errors["physics_post_conditioned_actuator"].append(vector(downstream(pred,row))-vector(row["full_post"]))
            gate_errors.append(abs(gate(pred,cfg)-row["advance_raw_gate"]))
            # Free response window conditioned on future *measured* loads/rewards.
            # The second arm receives measured allostatic-drive source after each
            # prediction, via the independently known actuator equation. No
            # target-state difference is fed back into a predictor.
            if window is None:
                window=deepcopy(pre);conditioned=deepcopy(pre)
                naive_window=deepcopy(pre);naive_reward_window=deepcopy(pre)
            naive_reward_window=reward_only(naive_reward_window,row,p)
            errors["window_persistence"].append(vector(naive_window)-target)
            errors["window_reward_only"].append(vector(naive_reward_window)-target)
            window=flow(window,row,p,cfg);conditioned=flow(conditioned,row,p,cfg)
            if window is not None and conditioned is not None:
                errors["physics_window_raw"].append(vector(window)-target)
                errors["physics_window_conditioned_prior_actuator"].append(vector(conditioned)-target)
                conditioned=downstream(conditioned,row)
            else:window=conditioned=naive_window=naive_reward_window=None
        for k,values in errors.items():
            pooled.setdefault(k,[]).extend(values)
        result[ep["name"]]=dict(rows=len(ep["records"]),abstain=abstain,observed_switches=switches,
                                 clock_mismatches=clock_fail,empirical_support=ridge_support,
                                 gate_max_abs=max(gate_errors,default=None),metrics={k:metric(v) for k,v in errors.items()})
    return dict(train_count=len(train),train_phases=model["phases"],test=result,
                pooled_metrics={k:metric(v) for k,v in pooled.items()})


def run():
    episodes=[collect(case,verify=case[0] in ("train-a","test-a","test-switch")) for case in CASES]
    return dict(baseline=BASELINE,channels=CHANNELS,episodes=episodes,results=evaluate(episodes))


if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
