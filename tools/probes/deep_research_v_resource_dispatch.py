#!/usr/bin/env python3
"""V168 training-only resource backend dispatch from actual native CPU timing reserve."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,DIM,data_sha256
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
from ziwago.research.packed_resource_state import PackedResourceState
THRESHOLDS=(0.,.0005,.001,.002,.005,.01,.02,.05,1.)
N=512
@torch.no_grad()
def run(path,ex,seed):
    import h5py
    rng=np.random.default_rng(seed);inventory=[];rows=[]
    with h5py.File(path/"shd_train.h5","r") as f:
        ids=[i for i in range(len(f["labels"])) if i not in ex["train"]]
        for idx in rng.permutation(ids):
            i=int(idx);x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
            if cropped:continue
            n=len(inventory);split="calibration" if n<12 else "reserve";frac=(.001,.005,.02,.05)[n%4]
            inventory.append(dict(index=i,split="train",role=split,speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x),growth_fraction=frac))
            native=GenesisSynapse(N,N,USSynapseCfg(density=.35),seed=seed+i);native.externally_clocked=True;native.learning_enabled=False
            dense=GenesisSynapse(N,N,USSynapseCfg(density=.35),seed=seed+i);dense.externally_clocked=True;dense.learning_enabled=False
            packed=PackedResourceState(native.u_syn,native.mask);packed.validate(native.mask)
            for t,v in enumerate(x):
                pre=v.repeat(N//DIM).clamp(0,.7);gln=(1.,2.,.01)[t%3];dt=(1.,.1,5.,1e-7)[t%4];native.glutamine_rate=gln
                if t in (40,80):
                    native.learning_enabled=True;torch.manual_seed(seed+i+t);p,s=native.structural_plasticity(max_frac=frac,error_level=.5,bdnf=.6,allow_pruning=False,allow_sprouting=True);native.learning_enabled=False
                    if p or not s:raise RuntimeError("native growth receipt")
                    dense.mask.copy_(native.mask);dense.u_syn.copy_(native.u_syn);packed=PackedResourceState(native.u_syn,native.mask);packed.validate(native.mask)
                ex_fraction=len(packed.indices)/(N*N)
                native.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=False)
                # Alternate timing order by tick to reduce cache/order bias.
                def dense_step():
                    a=time.perf_counter_ns();dense._recover_resource(dt,gln)
                    if pre.max()>0:dense.u_syn.sub_((pre[None,:]*dense.mask).clamp_(0,1),alpha=.15).clamp_(min=.05)
                    return time.perf_counter_ns()-a
                def packed_step():
                    a=time.perf_counter_ns();packed.step(pre,dt,gln,native.mask,verify_mask=False);return time.perf_counter_ns()-a
                if t%2:dtime=dense_step();ptime=packed_step()
                else:ptime=packed_step();dtime=dense_step()
                if not torch.equal(dense.u_syn.view(torch.int32),native.u_syn.view(torch.int32)) or not torch.equal(packed.materialize(native.mask).view(torch.int32),native.u_syn.view(torch.int32)):raise RuntimeError("native dispatch parity")
                rows.append(dict(seed=seed,index=i,role=split,tick=t,exception_fraction=ex_fraction,dense_ns=dtime,packed_ns=ptime))
            if len(inventory)==24:break
    return dict(seed=seed,inventory=inventory,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (3061,3067):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);ex["train"].update(i["index"] for i in r["inventory"]);print(seed,flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    def score(v,threshold):
        return sum(r["packed_ns"] if r["exception_fraction"]<=threshold else r["dense_ns"] for r in v)
    cal=[r for r in rows if r["role"]=="calibration"];reserve=[r for r in rows if r["role"]=="reserve"];grid=[(t,score(cal,t)) for t in THRESHOLDS];best=min(grid,key=lambda x:(x[1],x[0]))[0]
    s=dict(actual_native_synapse_ticks=len(rows),calibration_rows=len(cal),reserve_rows=len(reserve),calibration_grid=grid,selected_exception_fraction=best,reserve_dense_ms=sum(r["dense_ns"] for r in reserve)/1e6,reserve_packed_ms=sum(r["packed_ns"] for r in reserve)/1e6,reserve_dispatch_ms=score(reserve,best)/1e6,reserve_oracle_lower_ms=sum(min(r["dense_ns"],r["packed_ns"]) for r in reserve)/1e6,reserve_packed_ticks=sum(r["exception_fraction"]<=best for r in reserve),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
