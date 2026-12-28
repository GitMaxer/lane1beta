#!/usr/bin/env python3
"""V167 exact packed native resource-state isolated CPU scaling, actual SHD event traces."""
from __future__ import annotations
import argparse,json,sys,time,math
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,DIM,data_sha256
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.packed_resource_state import PackedResourceState
WIDTHS=(32,128,512)
@torch.no_grad()
def run(path,ex,seed):
    import h5py
    rng=np.random.default_rng(seed);inventory=[];rows=[]
    with h5py.File(path/"shd_train.h5","r") as f:
        ids=[i for i in range(len(f["labels"])) if i not in ex["train"]]
        for idx in rng.permutation(ids):
            i=int(idx);x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
            if cropped:continue
            inventory.append(dict(index=i,split="train",speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x)))
            for n in WIDTHS:
                # The actual 32-channel event stream is tiled, not a learned
                # bigger corpus or full native organism configuration.
                syn=GenesisSynapse(n,n,USSynapseCfg(density=.35),seed=seed+i+n);syn.externally_clocked=True;syn.learning_enabled=False
                dense=GenesisSynapse(n,n,USSynapseCfg(density=.35),seed=seed+i+n);dense.externally_clocked=True;dense.learning_enabled=False
                packed=PackedResourceState(syn.u_syn,syn.mask);packed.validate(syn.mask);raw_ops=compact_ops=0;native_ticks=0
                t_dense=0;t_compact=0;phase="homogeneous"
                def record():
                    return dict(seed=seed,index=i,width=n,phase=phase,actual_native_ticks=native_ticks,dense_positions=raw_ops,packed_positions=compact_ops,raw_bytes=syn.u_syn.numel()*4,packed_bytes=packed.storage(),dense_us=t_dense/1000/max(1,native_ticks),packed_us=t_compact/1000/max(1,native_ticks))
                for t,v in enumerate(x):
                    pre=v.repeat(n//DIM).clamp(0,.7);gln=(1.,2.,.01)[t%3];dt=(1.,.1,5.,1e-7)[t%4];syn.glutamine_rate=gln
                    syn.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=False)
                    # Compare independently advanced dense resource-only native
                    # recovery and expenditure, not the other clock traces.
                    a=time.perf_counter_ns();dense._recover_resource(dt,gln)
                    if pre.max()>0:dense.u_syn.sub_((pre[None,:]*dense.mask).clamp_(0,1),alpha=.15).clamp_(min=.05)
                    t_dense+=time.perf_counter_ns()-a
                    a=time.perf_counter_ns();nops=packed.step(pre,dt,gln,syn.mask,verify_mask=False);t_compact+=time.perf_counter_ns()-a
                    compact_ops+=nops;raw_ops+=syn.u_syn.numel();native_ticks+=1
                    if not torch.equal(dense.u_syn.view(torch.int32),syn.u_syn.view(torch.int32)) or not torch.equal(packed.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32)):raise RuntimeError("actual native resource benchmark parity")
                    if t==59:
                        rows.append(record());phase="morphed";native_ticks=raw_ops=compact_ops=t_dense=t_compact=0
                        syn.learning_enabled=True;torch.manual_seed(seed+i+n);p,s=syn.structural_plasticity(max_frac=.05,error_level=.5,bdnf=.6,allow_pruning=False,allow_sprouting=True);syn.learning_enabled=False
                        if p or not s:raise RuntimeError("missing actual native growth")
                        # Resource-only baseline re-seeded from actual new topology.
                        dense.mask.copy_(syn.mask);dense.u_syn.copy_(syn.u_syn);packed=PackedResourceState(syn.u_syn,syn.mask);packed.validate(syn.mask)
                rows.append(record())
            if len(inventory)==6:break
    return dict(seed=seed,inventory=inventory,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (3041,3049):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);ex["train"].update(i["index"] for i in r["inventory"]);print(seed,flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for n in WIDTHS:
        for phase in ("homogeneous","morphed"):
            rr=[r for r in rows if r["width"]==n and r["phase"]==phase]
            metrics[f"{n}:{phase}"]=dict(n=len(rr),native_ticks=sum(r["actual_native_ticks"] for r in rr),dense_positions=sum(r["dense_positions"] for r in rr),packed_positions=sum(r["packed_positions"] for r in rr),raw_bytes=int(np.median([r["raw_bytes"] for r in rr])),packed_bytes=int(np.median([r["packed_bytes"] for r in rr])),dense_median_us=float(np.median([r["dense_us"] for r in rr])),packed_median_us=float(np.median([r["packed_us"] for r in rr])))
    s=dict(metrics=metrics,actual_native_synapse_ticks=sum(r["actual_native_ticks"] for r in rows),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
