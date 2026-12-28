#!/usr/bin/env python3
"""V251 fixed random sign broadcast local resource credit, matched native acoustic source."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,split_indices,DIM,BINS
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.factor_resource_eligibility import FactorResourceEligibility
from ziwago.research.affine_eligibility_window import AffineEligibilityWindow,coefficients
import math
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
@torch.no_grad()
def simulate(seed,x,g,w,track,mode):
    s=GenesisSynapse(DIM,64,USSynapseCfg(density=.1),seed=seed);s.mask.copy_(w>0);s._invalidate_mask_cache();s.w_slow.copy_(2.*w);s.w_fast.zero_();s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=16.
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64)
    f=FactorResourceEligibility(s.mask);window=AffineEligibilityWindow(DIM);cnt=torch.zeros(DIM,dtype=torch.float64);m=s.mask;ix=m.to(torch.long).argmax(0);cols=torch.arange(DIM);active=m.any(0);features=[];J=[];rate=[];count=torch.zeros(64);spikes=0
    wsha=data_sha256(s.w_slow);half=len(x)//2
    for t,v in enumerate(x):
        base=v.clamp(0,.35);early=t<half;pre=base*g if early else base
        # Gain changes only the resource spend; input drive itself is unscaled.
        ampa=s.drive(v[None]);out=pool.step(ampa,zero,zero,capture_refractory_dwell=True);r=out.refractory_dwell_summary
        if not r["valid"] or r["emitted_supra_count"]!=int(out.s.sum()):raise RuntimeError("native comparator mismatch")
        count+=out.s[0];spikes+=int(out.s.sum())
        before=s.u_syn.clone();s.advance_time(1.,s_pre=pre,s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=True)
        if track:
            dpre=base if early else torch.zeros_like(base)
            if mode in ("affine","random_sign","readout_sign"):
                a,b=coefficients(before,s.u_syn,pre,dpre,1.,16.,m);window.add(a,b)
            else:
                window.ticks+=1;cnt+=dpre.double()
            if window.ticks==12 or t in (half-1,len(x)-1):
                n=window.ticks
                if mode in ("affine","random_sign","readout_sign"):f.e=window.apply(f.e)
                else:
                    rho=math.exp(-16./500.);f.e=(rho**n*f.e-.15*rho**((n-1)/2)*cnt)*active
                window.reset();cnt.zero_()
        if t in (half-1,len(x)-1):
            u=s.u_syn[ix,cols]
            if ((s.u_syn!=u[None,:])&m).any():raise RuntimeError("native resource not factorable")
            features.append(torch.where(active,1.-u,torch.zeros_like(u)));rate.append(count/max(1,half));count.zero_()
            if track:J.append(-f.e.clone())
    if data_sha256(s.w_slow)!=wsha:raise RuntimeError("native immutable projection changed")
    return torch.cat(features+rate),torch.stack(J) if track else None,spikes
@torch.no_grad()
def run(path,prior,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5))
    inventory=[];rec={"fit":[],"validation":[],"test":[]};calls=spikes=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as tr,h5py.File(path/"shd_test.h5","r") as te:
        tr_s=set(map(int,tr["extra/speaker"][:]));te_s=set(map(int,te["extra/speaker"][:]))-tr_s;valid_s=set(sorted(tr_s)[-3:]);fit_s=tr_s-valid_s
        for row in prior["inventory"]:
            i=row["index"];f=tr if row["split"]=="train" else te;role=row["role"];x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
            if cropped or data_sha256(x)!=row["input_sha256"]:raise RuntimeError("matched recording drift")
            inventory.append(row);rec[role].append((i,x,row["label"]))
    def collect(rr,gain,track=False,mode="affine"):
        nonlocal calls,spikes
        xs=[];ys=[];js=[];ss=[]
        for _,x,label in rr:
            a,j,k=simulate(seed,x,gain,w,track,mode);calls+=1;spikes+=k;xs.append(a);ys.append(label);ss.append(k)
            if track:js.append(j)
        return torch.stack(xs),torch.nn.functional.one_hot(torch.tensor(ys),20).float(),torch.stack(js) if track else None,ss
    results=[];hist={};fbgen=torch.Generator().manual_seed(seed+801);feedback=torch.where(torch.rand((2*DIM,20),generator=fbgen)>.5,1.,-1.)
    for arm in ("random_sign","readout_sign"):
        gain=torch.ones(DIM);m=torch.zeros_like(gain);v=m.clone();history=[];best=None
        for epoch in range(6):
            x,y,J,ss=collect(rec["fit"],gain,True,arm);read=fit(x,y);pred=scores(x,read);vx,vy,_,vs=collect(rec["validation"],gain);vp=scores(vx,read);correct=int((vp.argmax(1)==vy.argmax(1)).sum());loss=float((vp-vy).square().mean())
            history.append(dict(epoch=epoch,validation_correct=correct,validation_loss=loss,fit_loss=float((pred-y).square().mean()),gain=gain.tolist(),fit_spikes=sum(ss),validation_spikes=sum(vs)))
            key=(correct,-loss,-epoch)
            if best is None or key>best[0]:best=(key,gain.clone(),epoch)
            if epoch<5:
                # Deliberately partial gradient: exact local resource trace only,
                # no derivative through spike comparator or readout refitting.
                fb=feedback if arm=="random_sign" else read[:2*DIM].sign();featgrad=(2*(pred-y)@fb.T/20).reshape(len(x),2,DIM)
                grad=(featgrad.double()*J).sum(1).mean(0).float()+.001*(gain-1.)
                m=.9*m+.1*grad;v=.999*v+.001*grad.square();gain=(gain-.04*(m/(1-.9**(epoch+1)))/(torch.sqrt(v/(1-.999**(epoch+1)))+1e-8)).clamp(.5,1.5)
        gain=best[1];x,y,_,_=collect(rec["fit"]+rec["validation"],gain);tx,ty,_,ts=collect(rec["test"],gain)
        hist[arm]=dict(selected_epoch=best[2],history=history,gain=gain.tolist())
        for mode,sl in (("combined",slice(None)),("resource",slice(0,2*DIM)),("rate",slice(2*DIM,None))):
            read=fit(x[:,sl],y);p=scores(tx[:,sl],read)
            for (n,_,label),a,k in zip(rec["test"],p,ts,strict=True):results.append(dict(seed=seed,index=n,arm=arm,encoding=mode,label=label,prediction=int(a.argmax()),correct=int(a.argmax())==label,mse=float((a-torch.nn.functional.one_hot(torch.tensor(label),20)).square().mean()),spikes=k))
    return dict(seed=seed,inventory=inventory,actual_native_runs=calls,actual_native_ticks=calls*BINS,actual_native_spikes=spikes,history=hist,rows=results,fit_speakers=sorted(fit_s),validation_speakers=sorted(valid_s),test_speakers=sorted(te_s))
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);prior=json.loads(a.matched_inventory.read_text());runs=[];rows=[]
    if prior["asset_hashes"]!=m:raise ValueError("matched manifest drift")
    for p in prior["runs"][:1]:
        seed=p["seed"];r=run(a.assets,p,seed);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_native_ticks"],r["actual_native_spikes"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,matched_source=str(a.matched_inventory),repeat_source_intentional=True,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ("random_sign","readout_sign"):
        for mode in ("combined","resource","rate"):
            v=[r for r in rows if r["arm"]==arm and r["encoding"]==mode];metrics[f"{arm}:{mode}"]=dict(n=len(v),correct=sum(r["correct"] for r in v),mean_mse=sum(r["mse"] for r in v)/len(v),test_spikes=sum(r["spikes"] for r in v))
    reference=prior["runs"][0]["history"]["local"];s=dict(metrics=metrics,prior_selected_epoch=reference["selected_epoch"],selected_epochs={k:v["selected_epoch"] for k,v in runs[0]["history"].items()},actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_runs=sum(r["actual_native_runs"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
