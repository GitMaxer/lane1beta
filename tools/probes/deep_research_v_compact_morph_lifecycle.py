#!/usr/bin/env python3
"""V253 actual compact-only native local clock and actual morphology transitions."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
from functools import wraps
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import DIM,event_bins
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.compact_only_synapse import CompactOnlySynapse
from ziwago.research.packed_resource_topology import rebind_after_resets,rebase_modal
from ziwago.organism.trainer_handoff import data_sha256
def tensors(s):return {k:v for k,v in vars(s).items() if isinstance(v,torch.Tensor)}
@torch.no_grad()
def morph(s,seed):
    s.learning_enabled=True;s.spine_health[s.mask]=.2;torch.manual_seed(seed);native=s._reset_edge_state;coords=[]
    @wraps(native)
    def watch(rows,cols,*args,**kw):
        coords.extend((rows.detach().cpu().long()*s.n_pre+cols.detach().cpu().long()).tolist());return native(rows,cols,*args,**kw)
    s._reset_edge_state=watch
    try:a,b=s.structural_plasticity(prune_thresh=.3,max_frac=.05,error_level=.5,bdnf=.6,allow_pruning=True,allow_sprouting=True)
    finally:delattr(s,"_reset_edge_state");s.learning_enabled=False
    if len(coords)!=a+b:raise RuntimeError("native reset receipt mismatch")
    return a,b,coords
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);inv=[];rows=[]
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);inv.append(dict(index=name,split="Train",sha256=h,events=rc["events"],input_sha256=data_sha256(x)))
            a=GenesisSynapse(DIM,128,USSynapseCfg(density=.35),seed=seed);b=GenesisSynapse(DIM,128,USSynapseCfg(density=.35),seed=seed)
            for s in (a,b):s.externally_clocked=True;s.learning_enabled=False
            candidate=CompactOnlySynapse(b);state=candidate.state;transitions=[];updates=0;native_ns=packed_ns=0
            for i,p in enumerate(x):
                pre=p.clamp(0,.7);dt=(1.,.1,5.,1e-7)[i%4];gln=(1.,2.,16.,.01)[i%4];a.glutamine_rate=b.glutamine_rate=gln
                if not torch.equal(a.drive(pre[None]).view(torch.int32),b.drive(pre[None]).view(torch.int32)):raise RuntimeError("actual drive mismatch")
                t=time.perf_counter_ns();a.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=False);native_ns+=time.perf_counter_ns()-t
                t=time.perf_counter_ns();updates+=candidate.advance(dt,pre);packed_ns+=time.perf_counter_ns()-t
                if hasattr(b,"u_syn") or not torch.equal(a.u_syn.view(torch.int32),candidate.audit_resource().view(torch.int32)):raise RuntimeError("actual compact-only resource mismatch")
                va=tensors(a);del va["u_syn"];vb=tensors(b)
                if va.keys()!=vb.keys() or any(not torch.equal(va[j],vb[j]) for j in va):raise RuntimeError("actual native tensor mismatch")
                if i in (len(x)//3-1,2*len(x)//3-1):
                    old=b.mask.clone();t=time.perf_counter_ns();candidate.close();close_ns=time.perf_counter_ns()-t
                    na,sa,ra=morph(a,seed+i);nb,sb,rb=morph(b,seed+i)
                    if (na,sa,ra)!=(nb,sb,rb) or not torch.equal(a.mask,b.mask):raise RuntimeError("matched actual native morphology mismatch")
                    t=time.perf_counter_ns();receipt=rebind_after_resets(state,old,b.mask,torch.tensor(rb,dtype=torch.int64));before=state.storage();rebase=rebase_modal(state,b.mask);candidate=CompactOnlySynapse(b,reuse_state=state);transition_ns=time.perf_counter_ns()-t
                    if candidate.state is not state or not torch.equal(a.u_syn.view(torch.int32),candidate.audit_resource().view(torch.int32)):raise RuntimeError("actual native rebind state mismatch")
                    transitions.append(dict(tick=i,prune=nb,sprout=sb,close_ns=close_ns,rebind_open_ns=transition_ns,before_rebase_bytes=before,after_rebase_bytes=state.storage(),**receipt,**rebase))
            candidate.close()
            if not torch.equal(a.u_syn,b.u_syn):raise RuntimeError("actual final native resource mismatch")
            rows.append(dict(seed=seed,index=name,ticks=len(x),native_ns=native_ns,packed_ns=packed_ns,logical_packed_positions=updates,logical_dense_positions=len(x)*a.u_syn.numel(),final_resource_bytes=a.u_syn.numel()*4,final_packed_bytes=state.storage(),transitions=transitions))
            if len(inv)==16:break
    return dict(seed=seed,inventory=inv,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (4031,4049):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    v=[t for r in rows for t in r["transitions"]];s=dict(actual_native_clock_calls=2*sum(r["ticks"] for r in rows),actual_native_drives=2*sum(r["ticks"] for r in rows),initial_dense_seeds=len(rows),actual_reopens=len(v),totals={k:sum(r[k] for r in rows) for k in ("native_ns","packed_ns","logical_packed_positions","logical_dense_positions","final_resource_bytes","final_packed_bytes")},topology={k:sum(r[k] for r in v) for k in ("prune","sprout","same_final_reset_edges","close_ns","rebind_open_ns","before_rebase_bytes","after_rebase_bytes")},release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
