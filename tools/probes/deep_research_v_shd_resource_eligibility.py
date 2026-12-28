#!/usr/bin/env python3
"""V135 frozen resource-state delayed gain credit, unseen speaker SHD reserve."""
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
from ziwago.research.resource_eligibility import ResourceEligibility
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def simulate(seed,x,g,track):
    # Fresh actual synapse; same native fixed excitatory weights/mask across arms.
    syn=GenesisSynapse(DIM,16,USSynapseCfg(density=.65),seed=seed);syn.externally_clocked=True;syn.learning_enabled=False;syn.glutamine_rate=1.
    base_hash=data_sha256(syn.w_slow);e=ResourceEligibility(syn.mask)
    for t in range(32):
        base=x[t].clamp(0,.35);active=8<=t<20;pre=base*g if active else base
        before=syn.u_syn.clone();syn.advance_time(1.,s_pre=pre,decay_weights=False,plasticity_enabled=False)
        if track:e.step(before,syn.u_syn,pre,base if active else torch.zeros_like(base),1.,1.)
    # Read actual delayed native drive using fixed real later event mass, no gain.
    probe=x[32:36].sum(0).clamp(0,.8);y=syn.drive(probe[None])[0].clone()
    if data_sha256(syn.w_slow)!=base_hash:raise RuntimeError("native frozen weight changed")
    j=e.drive_jacobian(syn.w_slow+syn.w_fast,probe,syn.stp_gain) if track else None
    return y,j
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
                if cropped or not x[8:20].norm() or not x[32:36].norm():continue
                inventory.append(dict(index=i,split=key,speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x)))
                records[split].append((i,x))
                if len(records[split])==20:break
            if len(records[split])!=20:raise RuntimeError("insufficient actual source")
    teacher=torch.ones(DIM);teacher[:8]=torch.tensor([.65,1.35,.75,1.25,.7,1.3,.8,1.2])
    tr=[];te=[]
    for split,target in (("Train",tr),("Test",te)):
        for name,x in records[split]:
            y,_=simulate(seed,x,teacher,False);calls+=1;target.append((name,x,y))
    g=torch.ones(DIM);m=torch.zeros(DIM);v=m.clone();history=[];fd=[]
    # Audit derivative on four fresh training traces with actual native finite difference.
    for name,x,_ in tr[:4]:
        y,j=simulate(seed,x,g,True);a,_=simulate(seed,x,g+.001,False);b,_=simulate(seed,x,g-.001,False);calls+=3
        fd.append(dict(index=name,max_abs=float(((a-b).double()/.002-j.sum(1)).abs().max()),analytic_norm=float(j.norm())))
    for epoch in range(12):
        grad=torch.zeros(DIM,dtype=torch.float64);loss=0.
        for _,x,target in tr:
            y,j=simulate(seed,x,g,True);calls+=1;err=y.double()-target.double();loss+=float(err.square().mean());grad+=2*(err[:,None]*j).mean(0)
        grad=(grad/len(tr)).float();m=.9*m+.1*grad;v=.999*v+.001*grad.square();g=(g-.035*(m/(1-.9**(epoch+1)))/(torch.sqrt(v/(1-.999**(epoch+1)))+1e-8)).clamp(.5,1.5)
        history.append(dict(epoch=epoch,loss=loss/len(tr),gradient_norm=float(grad.norm())))
    rows=[]
    for name,x,target in te:
        for arm,gg in (("frozen_instant_no_path",torch.ones(DIM)),("resource_eligibility",g)):
            y,_=simulate(seed,x,gg,False);calls+=1;rows.append(dict(seed=seed,index=name,arm=arm,mse=float((y-target).square().mean()),mean_abs=float((y-target).abs().mean())))
    return dict(seed=seed,inventory=inventory,actual_native_synapse_runs=calls,actual_native_synapse_ticks=calls*32,finite_difference=fd,history=history,learned_gain=g.tolist(),rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2551,2557):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);[ex[i["split"]].add(i["index"]) for i in r["inventory"]];print(seed,r["actual_native_synapse_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={m:dict(n=len(rr),mean_mse=sum(r["mse"] for r in rr)/len(rr),mean_abs=sum(r["mean_abs"] for r in rr)/len(rr)) for m in ("frozen_instant_no_path","resource_eligibility") if (rr:=[r for r in rows if r["arm"]==m])}
    s=dict(metrics=metrics,actual_native_synapse_ticks=sum(r["actual_native_synapse_ticks"] for r in runs),actual_native_synapse_runs=sum(r["actual_native_synapse_runs"] for r in runs),max_fd_abs=max(x["max_abs"] for r in runs for x in r["finite_difference"]),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
