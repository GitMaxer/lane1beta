#!/usr/bin/env python3
"""V156 frozen model expansion selection, fresh acoustic unseen speaker reserve."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,DIM
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
from ziwago.research.joint_resource_eligibility import JointResourceEligibility
from ziwago.research.resource_model_selection import bounded_step,select_expansion
from ziwago.organism.trainer_handoff import data_sha256
CH=tuple(range(8));PROBES=(26,40)
@torch.no_grad()
def simulate(seed,x,theta,track):
    syn=GenesisSynapse(DIM,16,USSynapseCfg(density=.65),seed=seed);syn.externally_clocked=True;syn.learning_enabled=False
    e=JointResourceEligibility(syn.mask,CH);base_sha=data_sha256(syn.w_slow);outputs=[];Jac=[]
    g=torch.ones(DIM);g[list(CH)]=theta[:8]
    for t in range(41):
        if t in PROBES:
            probe=x[t:t+4].sum(0).clamp(0,.8)
            # Controlled output-stage teacher mismatch, hidden from learner.
            syn.stp_gain=float(theta[9]) if len(theta)==10 else 1.
            y=syn.drive(probe[None])[0].clone();outputs.append(y)
            if track:
                j=e.jacobian(syn.w_slow+syn.w_fast,probe,syn.stp_gain)
                if len(theta)==10:
                    syn.stp_gain=1.;out_deriv=syn.drive(probe[None])[0].double()
                    j=torch.cat((j,out_deriv[:,None]),dim=1)
                Jac.append(j)
            syn.stp_gain=1.
        if t==40:break
        base=x[t].clamp(0,.35);active=8<=t<20;pre=base*g if active else base;syn.glutamine_rate=float(theta[8]) if active else 1.
        before=syn.u_syn.clone();syn.advance_time(1.,s_pre=pre,decay_weights=False,plasticity_enabled=False)
        if track:e.step(before,syn.u_syn,pre,base if active else torch.zeros_like(base),1.,syn.glutamine_rate,float(active))
    if data_sha256(syn.w_slow)!=base_sha:raise RuntimeError("native frozen weight changed")
    return torch.stack(outputs),torch.stack(Jac) if track else None
@torch.no_grad()
def run(path,ex,seed):
    import h5py
    rng=np.random.default_rng(seed);records={"Train":[],"Test":[]};inventory=[];calls=0
    with h5py.File(path/"shd_train.h5","r") as tr,h5py.File(path/"shd_test.h5","r") as te:
        tr_s=set(map(int,tr["extra/speaker"][:]));te_s=set(map(int,te["extra/speaker"][:]))-tr_s
        for split,key,f,speakers in (("Train","train",tr,tr_s),("Test","test",te,te_s)):
            candidates=[i for i in range(len(f["labels"])) if i not in ex[key] and int(f["extra/speaker"][i]) in speakers]
            for i in rng.permutation(candidates):
                i=int(i);x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
                if cropped or not x[8:20].norm() or not all(x[t:t+4].norm() for t in PROBES):continue
                inventory.append(dict(index=i,split=key,speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x)))
                records[split].append((i,x))
                if len(records[split])==20:break
            if len(records[split])!=20:raise RuntimeError("insufficient actual source")
    teacher=torch.tensor([.65,1.35,.75,1.25,.7,1.3,.8,1.2,4.]);init=torch.ones(9);targets={}
    for miss in (False,True):
        true=torch.cat((teacher,torch.tensor([1.05 if miss else 1.])))
        for split,rr in records.items():
            for n,x in rr:
                y,_=simulate(seed,x,true,False);calls+=1;targets[miss,split,n]=y
    # Finite difference actual expanded native output-gain partial.
    fd=[]
    ini=torch.ones(10);d=torch.zeros(10);d[-1]=.001
    for n,x in records["Train"][:4]:
        y,j=simulate(seed,x,ini,True);p,_=simulate(seed,x,ini+d,False);m,_=simulate(seed,x,ini-d,False);calls+=3
        fd.append(dict(index=n,max_abs=float(((p-m).double()/.002-j[:,:,-1]).abs().max())))
    rows=[];hist={}
    def fit(arm,miss,rr,epochs=8):
        nonlocal calls
        size=9 if arm=="base" else 10;t=torch.ones(size)
        lo=torch.tensor([.5]*8+[.1]+([.8] if size==10 else []));hi=torch.tensor([1.5]*8+[6.]+([1.2] if size==10 else []));steps=[]
        for epoch in range(epochs):
            jac=[];errors=[]
            for n,x in rr:
                y,J=simulate(seed,x,t,True);calls+=1;err=y-targets[miss,"Train",n]
                jac.append(J.reshape(-1,size));errors.append(err.flatten())
            J=torch.cat(jac);err=torch.cat(errors);t,r=bounded_step(t,J,err,lo,hi)
            steps.append(dict(epoch=epoch,mse=float(err.square().mean()),theta=t.tolist(),**r))
        return t,steps
    for miss in (False,True):
        validation={};fit_rr=records["Train"][:15];va_rr=records["Train"][15:]
        for arm in ("base","expanded"):
            t,steps=fit(arm,miss,fit_rr);loss=[]
            for n,x in va_rr:
                y,_=simulate(seed,x,t,False);calls+=1;loss.append(float((y-targets[miss,"Train",n]).square().mean()))
            validation[arm]=sum(loss)/len(loss)
        selected=select_expansion(validation["base"],validation["expanded"]);condition="shifted" if miss else "matched"
        hist[condition]=dict(validation=validation,selected=selected,arms={})
        for arm in ("base","expanded"):
            t,steps=fit(arm,miss,records["Train"]);hist[condition]["arms"][arm]=steps
            for n,x in records["Test"]:
                y,_=simulate(seed,x,t,False);calls+=1;err=y-targets[miss,"Test",n]
                rows.append(dict(seed=seed,index=n,condition=condition,arm=arm,selected=arm==selected,mse=float(err.square().mean()),per_probe_mse=err.square().mean(1).tolist()))
    return dict(seed=seed,inventory=inventory,actual_native_synapse_runs=calls,actual_native_synapse_ticks=calls*40,finite_difference=fd,history=hist,teacher_theta=teacher.tolist(),rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2879,2887):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);[ex[i["split"]].add(i["index"]) for i in r["inventory"]];print(seed,r["actual_native_synapse_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for condition in ("matched","shifted"):
        for arm in ("base","expanded","selected"):
            v=[r for r in rows if r["condition"]==condition and (r["selected"] if arm=="selected" else r["arm"]==arm)]
            metrics[f"{condition}:{arm}"]=dict(n=len(v),mean_mse=sum(r["mse"] for r in v)/len(v),per_probe_mse=[sum(r["per_probe_mse"][j] for r in v)/len(v) for j in range(2)])
    s=dict(metrics=metrics,actual_native_synapse_ticks=sum(r["actual_native_synapse_ticks"] for r in runs),actual_native_synapse_runs=sum(r["actual_native_synapse_runs"] for r in runs),max_fd_abs=max(x["max_abs"] for r in runs for x in r["finite_difference"]),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
