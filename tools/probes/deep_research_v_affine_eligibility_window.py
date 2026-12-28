#!/usr/bin/env python3
"""V202 coarse learning-clock receipts from actual native resource transitions."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,math
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import DIM,event_bins
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.factor_resource_eligibility import FactorResourceEligibility
from ziwago.research.affine_eligibility_window import coefficients,AffineEligibilityWindow
from ziwago.organism.trainer_handoff import data_sha256
WINDOWS=(1,4,12,24,72)
@torch.no_grad()
def simulate(x,seed,gain,track):
    s=GenesisSynapse(DIM,64,USSynapseCfg(density=.65),seed=seed);s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=16.
    mask=s.mask;ix=mask.to(torch.long).argmax(0);cols=torch.arange(DIM);active=mask.any(0)
    exact=FactorResourceEligibility(mask);windows={w:AffineEligibilityWindow(DIM) for w in WINDOWS};e={w:torch.zeros(DIM,dtype=torch.float64) for w in WINDOWS};approx={w:torch.zeros(DIM,dtype=torch.float64) for w in WINDOWS};counts={w:torch.zeros(DIM,dtype=torch.float64) for w in WINDOWS}
    maxerr={w:0. for w in WINDOWS};approxerr={w:0. for w in WINDOWS};commits={w:0 for w in WINDOWS};resets=0
    for t,v in enumerate(x):
        base=v.clamp(0,.35);early=t<len(x)//2;pre=base*gain if early else base
        before=s.u_syn.clone();s.advance_time(1.,s_pre=pre,decay_weights=False,plasticity_enabled=False)
        if track:
            dpre=base if early else torch.zeros_like(base);a,b=coefficients(before,s.u_syn,pre,dpre,1.,16.,mask);exact.step(before,s.u_syn,pre,dpre,1.,16.);resets+=int(((a==0)&active).sum())
            for w in WINDOWS:
                p=windows[w];p.add(a,b);counts[w]+=dpre.double()
                if p.ticks==w or t==len(x)-1:
                    n=p.ticks;rho=math.exp(-16./500.);e[w]=p.apply(e[w])
                    # Coarse spike-count approximation omits intermediate saturation
                    # and weights all contributions by the midpoint of the bin.
                    approx[w]=(rho**n*approx[w]-.15*rho**((n-1)/2)*counts[w])*active
                    maxerr[w]=max(maxerr[w],float((e[w]-exact.e).abs().max()));approxerr[w]=max(approxerr[w],float((approx[w]-exact.e).abs().max()));p.reset();counts[w].zero_();commits[w]+=1
    u=s.u_syn[ix,cols];probe=x[-12:].sum(0).clamp(0,1);out=s.drive(probe[None])[0]
    return dict(u=u.clone(),out=out,active=active,exact=exact.e.clone(),approx=approx,maxerr=maxerr,approxerr=approxerr,commits=commits,resets=resets)
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);inv=[];rows=[]
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);base=simulate(x,seed,torch.ones(DIM),True);eps=.01
            plus=simulate(x,seed,torch.full((DIM,),1.+eps),False);minus=simulate(x,seed,torch.full((DIM,),1.-eps),False)
            fd=(plus["u"].double()-minus["u"].double())/(2*eps)
            if max(base["maxerr"].values())>2e-14:raise RuntimeError("affine trace composition differs from actual tick reference")
            inv.append(dict(index=name,split="Train",sha256=h,events=rc["events"],input_sha256=data_sha256(x)))
            for w in WINDOWS:
                rows.append(dict(seed=seed,index=name,window=w,commits=base["commits"][w],exact_max_error=base["maxerr"][w],count_max_error=base["approxerr"][w],count_final_rmse=float((base["approx"][w]-base["exact"]).square().mean().sqrt()),fd_rmse=float(((fd-base["exact"])*base["active"]).square().mean().sqrt()),resets=base["resets"]))
            if len(inv)==24:break
    return dict(seed=seed,inventory=inv,actual_native_ticks=len(inv)*72*3,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3593,3607):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_ticks"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for w in WINDOWS:
        v=[r for r in rows if r["window"]==w];metrics[w]=dict(n=len(v),commits=sum(r["commits"] for r in v),exact_max_error=max(r["exact_max_error"] for r in v),count_max_error=max(r["count_max_error"] for r in v),count_final_mean_rmse=sum(r["count_final_rmse"] for r in v)/len(v),fd_mean_rmse=sum(r["fd_rmse"] for r in v)/len(v),resets=sum(r["resets"] for r in v))
    s=dict(metrics=metrics,actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
