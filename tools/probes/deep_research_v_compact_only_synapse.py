#!/usr/bin/env python3
"""V231 actual compact-only native local resource owner no dense resident u_syn."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import DIM,event_bins
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.compact_only_synapse import CompactOnlySynapse
from ziwago.organism.trainer_handoff import data_sha256
WIDTHS=(64,256,512)
def tensors(s):return {k:v for k,v in vars(s).items() if isinstance(v,torch.Tensor)}
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);inv=[];rows=[]
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);inv.append(dict(index=name,split="Train",sha256=h,events=rc["events"],input_sha256=data_sha256(x)))
            for width in WIDTHS:
                a=GenesisSynapse(DIM,width,USSynapseCfg(density=.4),seed=seed);b=GenesisSynapse(DIM,width,USSynapseCfg(density=.4),seed=seed)
                for s in (a,b):s.externally_clocked=True;s.learning_enabled=False
                t=time.perf_counter_ns();candidate=CompactOnlySynapse(b);open_ns=time.perf_counter_ns()-t;native_ns=packed_ns=updates=native_drive_ns=packed_drive_ns=0;z=torch.zeros(width)
                for i,p in enumerate(x):
                    pre=p.clamp(0,.7);dt=(1.,.1,5.,1e-7)[i%4];gln=(1.,2.,16.,.01)[i%4];spend=i%3!=0;a.glutamine_rate=b.glutamine_rate=gln
                    t=time.perf_counter_ns();aa=a.drive(pre[None]);native_drive_ns+=time.perf_counter_ns()-t;t=time.perf_counter_ns();bb=b.drive(pre[None]);packed_drive_ns+=time.perf_counter_ns()-t
                    if not torch.equal(aa.view(torch.int32),bb.view(torch.int32)):raise RuntimeError("actual drive mismatch")
                    # Interleave measured order to reduce systematic timing bias.
                    if i%2:
                        t=time.perf_counter_ns();updates+=candidate.advance(dt,pre,z,spend=spend);packed_ns+=time.perf_counter_ns()-t
                        t=time.perf_counter_ns();a.advance_time(dt,s_pre=pre,s_post=z,decay_weights=False,plasticity_enabled=False,spend_resource=spend);native_ns+=time.perf_counter_ns()-t
                    else:
                        t=time.perf_counter_ns();a.advance_time(dt,s_pre=pre,s_post=z,decay_weights=False,plasticity_enabled=False,spend_resource=spend);native_ns+=time.perf_counter_ns()-t
                        t=time.perf_counter_ns();updates+=candidate.advance(dt,pre,z,spend=spend);packed_ns+=time.perf_counter_ns()-t
                    if hasattr(b,"u_syn") or not torch.equal(a.u_syn.view(torch.int32),candidate.audit_resource().view(torch.int32)):raise RuntimeError("actual compact-only resource mismatch")
                    va=tensors(a);del va["u_syn"];vb=tensors(b)
                    if va.keys()!=vb.keys() or any(not torch.equal(va[k],vb[k]) for k in va):raise RuntimeError("actual full native tensor receipt mismatch")
                t=time.perf_counter_ns();candidate.close();close_ns=time.perf_counter_ns()-t
                if not torch.equal(a.u_syn,b.u_syn):raise RuntimeError("resource restoration mismatch")
                # Force actual external topology writer after leaving compact-only scope.
                b.learning_enabled=True;torch.manual_seed(seed+width);np_,ns=b.structural_plasticity(max_frac=.05,error_level=.5,bdnf=.6,allow_pruning=False,allow_sprouting=True);b.learning_enabled=False
                try:candidate.advance(1.,x[-1].clamp(0,.7),z)
                except ValueError:refused=True
                else:refused=False
                if ns and not refused:raise RuntimeError("stale topology admitted")
                rows.append(dict(seed=seed,index=name,width=width,ticks=len(x),native_ns=native_ns,packed_ns=packed_ns,native_drive_ns=native_drive_ns,packed_drive_ns=packed_drive_ns,open_ns=open_ns,close_ns=close_ns,logical_packed_positions=updates,logical_dense_positions=len(x)*width*DIM,packed_storage=candidate.state.storage(),native_resource_bytes=width*DIM*4,sprouts=ns,stale_refused=refused))
            if len(inv)==12:break
    return dict(seed=seed,inventory=inv,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3847,3851):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for width in WIDTHS:
        v=[r for r in rows if r["width"]==width];metrics[width]={k:sum(r[k] for r in v) for k in ("ticks","native_ns","packed_ns","native_drive_ns","packed_drive_ns","open_ns","close_ns","logical_packed_positions","logical_dense_positions","packed_storage","native_resource_bytes","sprouts","stale_refused")}
    s=dict(metrics=metrics,actual_native_clock_calls=2*sum(r["ticks"] for r in rows),actual_native_drive_calls=2*sum(r["ticks"] for r in rows),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
