#!/usr/bin/env python3
"""V217 actual native variable dt/gln sparse local affine credit receipts."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,math,time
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
from ziwago.research.sparse_eligibility_receipt import SparseEligibilityReceipt
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def simulate(x,seed,gain,track):
    s=GenesisSynapse(DIM,64,USSynapseCfg(density=.65),seed=seed);s.externally_clocked=True;s.learning_enabled=False
    mask=s.mask;ix=mask.to(torch.long).argmax(0);cols=torch.arange(DIM);active=mask.any(0)
    exact=FactorResourceEligibility(mask);sparse=SparseEligibilityReceipt(DIM);affine=AffineEligibilityWindow(DIM)
    maxerr=receipt_err=affine_err=0.;trace_ns=receipt_ns=0
    for t,v in enumerate(x):
        dt=(.1,1.,2.,.5)[t%4];gln=(4.,16.,1.,8.)[t%4];s.glutamine_rate=gln
        base=v.clamp(0,.35);early=t<len(x)//2;pre=base*gain if early else base
        before=s.u_syn.clone();s.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=False)
        if track:
            dpre=base if early else torch.zeros_like(base);a,b=coefficients(before,s.u_syn,pre,dpre,dt,gln,mask);rho=math.exp(-dt*gln/500.)
            start=time.perf_counter_ns();exact.e=a*exact.e+b;trace_ns+=time.perf_counter_ns()-start
            start=time.perf_counter_ns();sparse.add(a,b,rho);receipt_ns+=time.perf_counter_ns()-start;affine.add(a,b)
            maxerr=max(maxerr,float((sparse.endpoint()-exact.e).abs().max()))
            if t%12==11 or t==len(x)-1:
                receipt_err=max(receipt_err,float((sparse.materialize_receipt()-exact.e).abs().max()));affine_err=max(affine_err,float((affine.apply(torch.zeros_like(exact.e))-exact.e).abs().max()))
    return dict(u=s.u_syn[ix,cols].clone(),active=active,exact=exact.e.clone(),maxerr=maxerr,receipt_err=receipt_err,affine_err=affine_err,trace_ns=trace_ns,receipt_ns=receipt_ns,**sparse.report())
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);inv=[];rows=[]
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);base=simulate(x,seed,torch.ones(DIM),True);eps=.01
            plus=simulate(x,seed,torch.full((DIM,),1.+eps),False);minus=simulate(x,seed,torch.full((DIM,),1.-eps),False);fd=(plus["u"].double()-minus["u"].double())/(2*eps)
            if max(base["maxerr"],base["receipt_err"],base["affine_err"])>2e-13:raise RuntimeError("sparse affine receipt mismatch")
            inv.append(dict(index=name,split="Train",sha256=h,events=rc["events"],input_sha256=data_sha256(x)))
            rows.append(dict(seed=seed,index=name,fd_rmse=float(((fd-base["exact"])*base["active"]).square().mean().sqrt()),**{k:v for k,v in base.items() if not isinstance(v,torch.Tensor)}))
            if len(inv)==24:break
    return dict(seed=seed,inventory=inv,actual_native_ticks=len(inv)*72*3,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3659,3671):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_ticks"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    s=dict(actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),n=len(rows),max_error=max(r["maxerr"] for r in rows),max_receipt_error=max(r["receipt_err"] for r in rows),affine_error=max(r["affine_err"] for r in rows),fd_mean_rmse=sum(r["fd_rmse"] for r in rows)/len(rows),totals={k:sum(r[k] for r in rows) for k in ("steps","additions","resets","modified_positions","surviving_events","lazy_state_bytes","receipt_bytes","dense_tick_coeff_bytes","trace_ns","receipt_ns")},release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
