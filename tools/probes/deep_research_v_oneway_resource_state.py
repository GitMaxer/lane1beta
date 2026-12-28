#!/usr/bin/env python3
"""V172 one-way native resource backend and exact uniform initializer."""
from __future__ import annotations
import argparse,json,sys,time
from functools import wraps
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,DIM,data_sha256
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.research.hybrid_resource_state import HybridResourceState,OneWayResourceState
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
            n=len(inventory);split="reserve";frac=(.001,.005,.02,.05)[n%4]
            inventory.append(dict(index=i,split="train",role=split,speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x),growth_fraction=frac))
            native=GenesisSynapse(N,N,USSynapseCfg(density=.35),seed=seed+i);native.externally_clocked=True;native.learning_enabled=False
            dense=GenesisSynapse(N,N,USSynapseCfg(density=.35),seed=seed+i);dense.externally_clocked=True;dense.learning_enabled=False
            packed=PackedResourceState(native.u_syn,native.mask);packed.validate(native.mask);a=time.perf_counter_ns();hybrid=HybridResourceState(native.u_syn,native.mask,.005);init_ns=time.perf_counter_ns()-a;a=time.perf_counter_ns();oneway=OneWayResourceState(native.u_syn,native.mask,.005);oneway_init_ns=time.perf_counter_ns()-a
            for t,v in enumerate(x):
                pre=v.repeat(N//DIM).clamp(0,.7);gln=(1.,2.,.01)[t%3];dt=(1.,.1,5.,1e-7)[t%4];native.glutamine_rate=gln
                transition_ns=init_ns if t==0 else 0;oneway_transition_ns=oneway_init_ns if t==0 else 0
                if t in (40,80):
                    old=native.mask.clone();coords=[];base=native._reset_edge_state
                    @wraps(base)
                    def watch(rows,cols,*args,**kw):
                        coords.extend((rows.detach().cpu().long()*N+cols.detach().cpu().long()).tolist());return base(rows,cols,*args,**kw)
                    native._reset_edge_state=watch;native.learning_enabled=True;torch.manual_seed(seed+i+t)
                    try:p,s=native.structural_plasticity(max_frac=frac,error_level=.5,bdnf=.6,allow_pruning=False,allow_sprouting=True)
                    finally:delattr(native,"_reset_edge_state");native.learning_enabled=False
                    if p or not s or len(coords)!=s:raise RuntimeError("native growth receipt")
                    dense.mask.copy_(native.mask);dense.u_syn.copy_(native.u_syn);packed=PackedResourceState(native.u_syn,native.mask);packed.validate(native.mask)
                    a=time.perf_counter_ns();hybrid.rebind(old,native.mask,torch.tensor(coords,dtype=torch.int64));transition_ns=time.perf_counter_ns()-a;a=time.perf_counter_ns();oneway.rebind(old,native.mask,torch.tensor(coords,dtype=torch.int64));oneway_transition_ns=time.perf_counter_ns()-a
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
                mode=hybrid.mode;tt=time.perf_counter_ns();hybrid.step(pre,dt,gln,native.mask);ht=time.perf_counter_ns()-tt
                om=oneway.mode;tt=time.perf_counter_ns();oneway.step(pre,dt,gln,native.mask);ot=time.perf_counter_ns()-tt
                if not torch.equal(oneway.materialize(native.mask).view(torch.int32),native.u_syn.view(torch.int32)):raise RuntimeError("actual one-way state mismatch")
                if not torch.equal(hybrid.materialize(native.mask).view(torch.int32),native.u_syn.view(torch.int32)):raise RuntimeError("actual hybrid resource state mismatch")
                if not torch.equal(dense.u_syn.view(torch.int32),native.u_syn.view(torch.int32)) or not torch.equal(packed.materialize(native.mask).view(torch.int32),native.u_syn.view(torch.int32)):raise RuntimeError("native dispatch parity")
                rows.append(dict(seed=seed,index=i,role=split,tick=t,exception_fraction=ex_fraction,dense_ns=dtime,packed_ns=ptime,hybrid_ns=ht,transition_ns=transition_ns,hybrid_mode=mode,hybrid_bytes=hybrid.storage(),oneway_ns=ot,oneway_transition_ns=oneway_transition_ns,oneway_mode=om,oneway_bytes=oneway.storage()))
            if len(inventory)==12:break
    return dict(seed=seed,inventory=inventory,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (3121,3137):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);ex["train"].update(i["index"] for i in r["inventory"]);print(seed,flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    s=dict(actual_native_synapse_ticks=len(rows),selected_exception_fraction=.005,reserve_dense_ms=sum(r["dense_ns"] for r in rows)/1e6,reserve_packed_ms=sum(r["packed_ns"] for r in rows)/1e6,hybrid_step_ms=sum(r["hybrid_ns"] for r in rows)/1e6,hybrid_transition_ms=sum(r["transition_ns"] for r in rows)/1e6,hybrid_total_ms=sum(r["hybrid_ns"]+r["transition_ns"] for r in rows)/1e6,hybrid_packed_ticks=sum(r["hybrid_mode"]=="packed" for r in rows),oneway_step_ms=sum(r["oneway_ns"] for r in rows)/1e6,oneway_transition_ms=sum(r["oneway_transition_ns"] for r in rows)/1e6,oneway_total_ms=sum(r["oneway_ns"]+r["oneway_transition_ns"] for r in rows)/1e6,oneway_packed_ticks=sum(r["oneway_mode"]=="packed" for r in rows),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
