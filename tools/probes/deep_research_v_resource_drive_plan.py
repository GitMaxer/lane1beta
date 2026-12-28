#!/usr/bin/env python3
"""V143 exact archive-factor effective drive on actual native structural states."""
from __future__ import annotations
import argparse,json,sys,hashlib,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,DIM,data_sha256
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
from ziwago.research.resource_column_archive import pack,unpack,archive_info
from ziwago.research.resource_drive_plan import ResourceDrivePlan
@torch.no_grad()
def run(path,ex,seed):
    import h5py
    rng=np.random.default_rng(seed);inventory=[];rows=[];ticks=0;sprouts=0;refused=0
    with h5py.File(path/"shd_train.h5","r") as f:
        ids=[i for i in range(len(f["labels"])) if i not in ex["train"]]
        for idx in rng.permutation(ids):
            i=int(idx);x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
            if cropped:continue
            syn=GenesisSynapse(DIM,64,USSynapseCfg(density=.35),seed=seed+i);syn.externally_clocked=True;syn.learning_enabled=False
            row=dict(index=i,split="train",speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x))
            if not x[:40].norm() or not x[40:80].norm():continue
            old=None;probe=x[80:100].sum(0).clamp(0,1)
            for t,p in enumerate(x):
                syn.advance_time(1.,s_pre=p.clamp(0,.7),decay_weights=False,plasticity_enabled=False);ticks+=1
                if t not in (39,79,119):continue
                if t in (79,119):
                    before_mask=syn.mask.clone();syn.learning_enabled=True;torch.manual_seed(seed+i+t)
                    nprune,nsprout=syn.structural_plasticity(max_frac=.05,error_level=.5,bdnf=.6,allow_pruning=False,allow_sprouting=True);syn.learning_enabled=False;sprouts+=nsprout
                    if nprune or int(syn.mask.sum())!=int(before_mask.sum())+nsprout:raise RuntimeError("native structural receipt mismatch")
                    if nsprout:
                        if old is None:raise RuntimeError("missing prior archive")
                        try:unpack(old,syn.mask,hashlib.sha256(old).hexdigest())
                        except ValueError:refused+=1
                        else:raise RuntimeError("stale mask archive accepted")
                else:nsprout=0
                first=pack(syn.u_syn,syn.mask);modal=pack(syn.u_syn,syn.mask,modal=True)
                plan=ResourceDrivePlan(modal,syn.mask,hashlib.sha256(modal).hexdigest());w=plan.weight(syn.w_slow,syn.w_fast,syn.mask,syn.stp_gain)
                if not torch.equal(w.view(torch.int32),syn._effective_weight().view(torch.int32)):raise RuntimeError("native effective weight not exact")
                batch=x[80:112].clamp(0,1);sparse=batch.clone();sparse[:,8:]=0.
                for name,data in (("dense_or_mixed",batch),("sparse",sparse),("zero",torch.zeros_like(batch))):
                    base=syn.drive(data);got=plan.drive(data,syn.w_slow,syn.w_fast,syn.mask,syn.stp_gain)
                    if not torch.equal(base,got):raise RuntimeError("actual native drive mismatch")
                    # Isolated stable-weight CPU read; verify mask once above,
                    # do not time digest or plan construction as per-query.
                    times={}
                    for arm,fn in (("native",lambda:syn.drive(data)),("factor",lambda:plan.drive(data,syn.w_slow,syn.w_fast,syn.mask,syn.stp_gain,verify_mask=False))):
                        t0=time.perf_counter_ns()
                        for _ in range(10):fn()
                        times[arm]=(time.perf_counter_ns()-t0)/10000
                    rows.append(dict(seed=seed,index=i,tick=t,kind=name,raw_resource_bytes=syn.u_syn.numel()*4,archive_bytes=len(modal),plan_bytes=plan.bytes(),exact=True,**times))
                old=modal
            inventory.append(row)
            if len(inventory)==20:break
    if len(inventory)!=20:raise RuntimeError("insufficient actual recordings")
    return dict(seed=seed,inventory=inventory,actual_native_synapse_ticks=ticks,actual_native_sprouts=sprouts,stale_mask_refusals=refused,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2683,2687):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);ex["train"].update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_sprouts"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for t in (39,79,119):
        for kind in ("dense_or_mixed","sparse","zero"):
            rr=[r for r in rows if r["tick"]==t and r["kind"]==kind]
            metrics[f"{t}:{kind}"]=dict(n=len(rr),raw=sum(r["raw_resource_bytes"] for r in rr),archive=sum(r["archive_bytes"] for r in rr),plan=sum(r["plan_bytes"] for r in rr),exact=sum(r["exact"] for r in rr),native_median_us=float(np.median([r["native"] for r in rr])),factor_median_us=float(np.median([r["factor"] for r in rr])))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_native_synapse_ticks","actual_native_sprouts","stale_mask_refusals")},release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
