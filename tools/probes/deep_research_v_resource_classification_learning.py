#!/usr/bin/env python3
"""V175 task-supervised local resource gain learning with recording-heldout selection."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import event_bins,DIM
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.factor_resource_eligibility import FactorResourceEligibility
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def simulate(seed,x,g,track):
    s=GenesisSynapse(DIM,16,USSynapseCfg(density=.65),seed=seed);s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=4.
    f=FactorResourceEligibility(s.mask);m=s.mask;ix=m.to(torch.long).argmax(0);cols=torch.arange(DIM);active=m.any(0);features=[];J=[]
    wsha=data_sha256(s.w_slow)
    for t,v in enumerate(x):
        base=v.clamp(0,.35);early=t<36;pre=base*g if early else base
        before=s.u_syn.clone();s.advance_time(1.,s_pre=pre,decay_weights=False,plasticity_enabled=False)
        if track:f.step(before,s.u_syn,pre,base if early else torch.zeros_like(base),1.,4.)
        if t in (35,71):
            u=s.u_syn[ix,cols]
            if ((s.u_syn!=u[None,:])&m).any():raise RuntimeError("native resource not factorable")
            features.append(torch.where(active,1.-u,torch.zeros_like(u)))
            if track:J.append(-f.e.clone())
    if data_sha256(s.w_slow)!=wsha:raise RuntimeError("native frozen synapse changed")
    return torch.cat(features),torch.stack(J) if track else None
def fit(x,y):
    a=torch.cat((x,torch.ones(len(x),1)),dim=1).double();return torch.linalg.solve(a.T@a+.1*torch.eye(a.shape[1],dtype=torch.float64),a.T@y.double()).float()
def scores(x,w):return torch.cat((x,torch.ones(len(x),1)),dim=1)@w
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);inventory=[];rec={"fit":[],"validation":[],"test":[]};calls=0
    for split,quota in (("Train",8),("Test",4)):
        with zipfile.ZipFile(path/(split+".zip")) as f:
            names=[n for n in f.namelist() if n.endswith(".bin") and n not in ex]
            for label in range(10):
                selected=0
                for n in rng.permutation(sorted(v for v in names if int(v.split("/")[1])==label)):
                    n=str(n);raw=f.read(n);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
                    if h in hashes or rc["cropped"]:continue
                    hashes.add(h);role=("fit" if selected<6 else "validation") if split=="Train" else "test"
                    inventory.append(dict(index=n,split=split,role=role,label=label,sha256=h,events=rc["events"]));rec[role].append((n,x,label));selected+=1
                    if selected==quota:break
                if selected!=quota:raise RuntimeError("not enough actual recordings")
    def collect(rr,g,track=False):
        nonlocal calls
        xs=[];ys=[];js=[]
        for _,x,label in rr:
            a,j=simulate(seed,x,g,track);calls+=1;xs.append(a);ys.append(label)
            if track:js.append(j)
        return torch.stack(xs),torch.nn.functional.one_hot(torch.tensor(ys),10).float(),torch.stack(js) if track else None
    results=[];hist={}
    for arm in ("frozen","local","shuffled"):
        g=torch.ones(DIM);m=torch.zeros_like(g);v=m.clone();history=[];best=None
        for epoch in range(9 if arm!="frozen" else 1):
            x,y,J=collect(rec["fit"],g,arm!="frozen");w=fit(x,y);pred=scores(x,w);vx,vy,_=collect(rec["validation"],g);vp=scores(vx,w);correct=int((vp.argmax(1)==vy.argmax(1)).sum());loss=float((vp-vy).square().mean())
            history.append(dict(epoch=epoch,validation_correct=correct,validation_loss=loss,fit_loss=float((pred-y).square().mean()),gain=g.tolist()))
            key=(correct,-loss,-epoch)
            if best is None or key>best[0]:best=(key,g.clone(),epoch)
            if arm!="frozen" and epoch<8:
                featgrad=(2*(pred-y)@w[:-1].T/10).reshape(len(x),2,DIM)
                grad=(featgrad.double()*J).sum(1).mean(0).float()+.001*(g-1.)
                if arm=="shuffled":grad=grad[torch.tensor(rng.permutation(DIM))]
                m=.9*m+.1*grad;v=.999*v+.001*grad.square();g=(g-.04*(m/(1-.9**(epoch+1)))/(torch.sqrt(v/(1-.999**(epoch+1)))+1e-8)).clamp(.5,1.5)
        g=best[1];x,y,_=collect(rec["fit"]+rec["validation"],g);w=fit(x,y);tx,ty,_=collect(rec["test"],g);p=scores(tx,w)
        hist[arm]=dict(selected_epoch=best[2],history=history,gain=g.tolist())
        for (n,_,label),a in zip(rec["test"],p,strict=True):results.append(dict(seed=seed,index=n,arm=arm,label=label,prediction=int(a.argmax()),correct=int(a.argmax())==label,mse=float((a-torch.nn.functional.one_hot(torch.tensor(label),10)).square().mean())))
    return dict(seed=seed,inventory=inventory,actual_native_synapse_runs=calls,actual_native_synapse_ticks=calls*72,history=hist,rows=results)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (3203,3209):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_synapse_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={m:dict(n=len(v),correct=sum(r["correct"] for r in v),mean_mse=sum(r["mse"] for r in v)/len(v)) for m in ("frozen","local","shuffled") if (v:=[r for r in rows if r["arm"]==m])}
    s=dict(metrics=metrics,actual_native_synapse_ticks=sum(r["actual_native_synapse_ticks"] for r in runs),actual_native_synapse_runs=sum(r["actual_native_synapse_runs"] for r in runs),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
