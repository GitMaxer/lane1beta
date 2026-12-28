#!/usr/bin/env python3
"""V193 fresh visual task-supervised local resource credit and actual native soma reserve."""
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
from tools.probes.deep_research_v_shd_local_resource_soma import simulate
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);gg=torch.Generator().manual_seed(seed);e=torch.eye(DIM);proj=torch.cat((e,(e+e[torch.randperm(DIM,generator=gg)])*.5));inventory=[];rec={"fit":[],"validation":[],"test":[]};calls=0;spikes=0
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
        nonlocal calls,spikes
        xs=[];ys=[];js=[];ss=[]
        for _,x,label in rr:
            a,j,k=simulate(seed,x,g,proj,track);calls+=1;spikes+=k;xs.append(a);ys.append(label);ss.append(k)
            if track:js.append(j)
        return torch.stack(xs),torch.nn.functional.one_hot(torch.tensor(ys),10).float(),torch.stack(js) if track else None,ss
    results=[];hist={}
    for arm in ("frozen","local","shuffled"):
        g=torch.ones(DIM);m=torch.zeros_like(g);v=m.clone();history=[];best=None
        for epoch in range(6 if arm!="frozen" else 1):
            x,y,J,ss=collect(rec["fit"],g,arm!="frozen");w=fit(x,y);pred=scores(x,w);vx,vy,_,vs=collect(rec["validation"],g);vp=scores(vx,w);correct=int((vp.argmax(1)==vy.argmax(1)).sum());loss=float((vp-vy).square().mean())
            history.append(dict(epoch=epoch,validation_correct=correct,validation_loss=loss,fit_loss=float((pred-y).square().mean()),gain=g.tolist(),fit_spikes=sum(ss),validation_spikes=sum(vs)))
            key=(correct,-loss,-epoch)
            if best is None or key>best[0]:best=(key,g.clone(),epoch)
            if arm!="frozen" and epoch<5:
                featgrad=(2*(pred-y)@w[:2*DIM].T/10).reshape(len(x),2,DIM)
                grad=(featgrad.double()*J).sum(1).mean(0).float()+.001*(g-1.)
                if arm=="shuffled":grad=grad[torch.tensor(rng.permutation(DIM))]
                m=.9*m+.1*grad;v=.999*v+.001*grad.square();g=(g-.04*(m/(1-.9**(epoch+1)))/(torch.sqrt(v/(1-.999**(epoch+1)))+1e-8)).clamp(.5,1.5)
        g=best[1];x,y,_,_=collect(rec["fit"]+rec["validation"],g);tx,ty,_,ts=collect(rec["test"],g)
        hist[arm]=dict(selected_epoch=best[2],history=history,gain=g.tolist())
        for mode,sl in (("combined",slice(None)),("resource",slice(0,2*DIM)),("rate",slice(2*DIM,None))):
            w=fit(x[:,sl],y);p=scores(tx[:,sl],w)
            for (n,_,label),a,k in zip(rec["test"],p,ts,strict=True):results.append(dict(seed=seed,index=n,arm=arm,encoding=mode,label=label,prediction=int(a.argmax()),correct=int(a.argmax())==label,mse=float((a-torch.nn.functional.one_hot(torch.tensor(label),10)).square().mean()),spikes=k))

    return dict(seed=seed,inventory=inventory,actual_native_synapse_runs=calls,actual_native_synapse_ticks=calls*72,actual_native_spikes=spikes,history=hist,rows=results)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (3463,3467):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_synapse_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for arm in ("frozen","local","shuffled"):
        for mode in ("combined","resource","rate"):
            v=[r for r in rows if r["arm"]==arm and r["encoding"]==mode];metrics[f"{arm}:{mode}"]=dict(n=len(v),correct=sum(r["correct"] for r in v),mean_mse=sum(r["mse"] for r in v)/len(v),test_spikes=sum(r["spikes"] for r in v))
    s=dict(metrics=metrics,actual_native_ticks=sum(r["actual_native_synapse_ticks"] for r in runs),actual_native_runs=sum(r["actual_native_synapse_runs"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
