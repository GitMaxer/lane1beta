#!/usr/bin/env python3
"""V234 frozen acoustic wide native compact resource active-column drive."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,BINS,BIN_SECONDS
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.compact_only_synapse import CompactOnlySynapse
from ziwago.research.compact_active_drive import compact_active_drive
from ziwago.organism.trainer_handoff import data_sha256
DIM=512
WIDTHS=(64,256)
def event_bins(times,units):
    times=np.asarray(times);units=np.asarray(units);k=np.floor(times/BIN_SECONDS).astype(np.int64);channel=(units.astype(np.int64)*DIM)//700;keep=k<BINS;counts=np.zeros((BINS,DIM),np.int64);np.add.at(counts,(k[keep],channel[keep]),1)
    if counts.sum()!=keep.sum():raise RuntimeError("event mass lost")
    return torch.from_numpy(np.log1p(counts).astype(np.float32)/4.),dict(events=len(times),cropped=int((~keep).sum()))
@torch.no_grad()
def run(path,ex,seed):
    rng=np.random.default_rng(seed);inv=[];rows=[]
    import h5py
    with h5py.File(path/"shd_train.h5","r") as f:
        ids=[i for i in range(len(f["labels"])) if i not in ex["train"]]
        for name in rng.permutation(ids):
            name=int(name);x,rc=event_bins(f["spikes/times"][name],f["spikes/units"][name])
            if rc["cropped"]:continue
            inv.append(dict(index=name,split="train",events=rc["events"],input_sha256=data_sha256(x),speaker=int(f["extra/speaker"][name])))
            for width in WIDTHS:
                a=GenesisSynapse(DIM,width,USSynapseCfg(density=.25),seed=seed);b=GenesisSynapse(DIM,width,USSynapseCfg(density=.25),seed=seed)
                for s in (a,b):s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=16.
                # Explicit actual active edge exception tests in both owners.
                idx=a.mask.nonzero()[:16]
                for s in (a,b):s.u_syn[idx[:,0],idx[:,1]]=.7
                candidate=CompactOnlySynapse(b);pa=USNeuronPool(width,USNeuronCfg(stochastic=False));pb=USNeuronPool(width,USNeuronCfg(stochastic=False));pa.reset_state(1);pb.reset_state(1);z=torch.zeros(1,width)
                native_ns=packed_ns=advance_native_ns=advance_packed_ns=cols=events=spikes=0;zero=sparse=full=0
                for i,p in enumerate(x):
                    x2=p[None]
                    if i%2:
                        t=time.perf_counter_ns();bb,used=compact_active_drive(candidate,x2);packed_ns+=time.perf_counter_ns()-t;t=time.perf_counter_ns();aa=a.drive(x2);native_ns+=time.perf_counter_ns()-t
                    else:
                        t=time.perf_counter_ns();aa=a.drive(x2);native_ns+=time.perf_counter_ns()-t;t=time.perf_counter_ns();bb,used=compact_active_drive(candidate,x2);packed_ns+=time.perf_counter_ns()-t
                    if not torch.equal(aa.view(torch.int32),bb.view(torch.int32)):raise RuntimeError("actual active-column drive mismatch")
                    cols+=used;zero+=used==0;sparse+=0<used<DIM;full+=used==DIM;events+=int(p.count_nonzero())
                    sa=pa.step(aa,z,z,capture_refractory_dwell=True);sb=pb.step(bb,z,z,capture_refractory_dwell=True)
                    if not torch.equal(sa.s,sb.s) or not torch.equal(pa.v_s.view(torch.int32),pb.v_s.view(torch.int32)):raise RuntimeError("actual native soma parity")
                    spikes+=int(sa.s.sum());pre=p.clamp(0,.35);t=time.perf_counter_ns();a.advance_time(1.,s_pre=pre,s_post=sa.s[0],decay_weights=False,plasticity_enabled=False);advance_native_ns+=time.perf_counter_ns()-t
                    t=time.perf_counter_ns();candidate.advance(1.,pre,sb.s[0]);advance_packed_ns+=time.perf_counter_ns()-t
                    if hasattr(b,"u_syn") or not torch.equal(a.u_syn.view(torch.int32),candidate.audit_resource().view(torch.int32)):raise RuntimeError("actual compact-only resource parity")
                candidate.close()
                if not torch.equal(a.u_syn,b.u_syn):raise RuntimeError("resource close mismatch")
                rows.append(dict(seed=seed,index=name,width=width,ticks=len(x),native_drive_ns=native_ns,packed_drive_ns=packed_ns,native_clock_ns=advance_native_ns,packed_clock_ns=advance_packed_ns,native_effective_columns=len(x)*DIM,packed_effective_columns=cols,zero_ticks=zero,sparse_ticks=sparse,full_ticks=full,input_nonzero=events,native_spikes=spikes,packed_storage=candidate.state.storage(),native_resource_bytes=width*DIM*4))
            if len(inv)==12:break
    return dict(seed=seed,inventory=inv,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3889,3907):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);ex["train"].update(i["index"] for i in r["inventory"]);print(seed,flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for width in WIDTHS:
        v=[r for r in rows if r["width"]==width];metrics[width]={k:sum(r[k] for r in v) for k in ("ticks","native_drive_ns","packed_drive_ns","native_clock_ns","packed_clock_ns","native_effective_columns","packed_effective_columns","zero_ticks","sparse_ticks","full_ticks","input_nonzero","native_spikes","packed_storage","native_resource_bytes")}
    s=dict(metrics=metrics,actual_native_clock_calls=2*sum(r["ticks"] for r in rows),actual_native_pool_ticks=2*sum(r["ticks"] for r in rows),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
