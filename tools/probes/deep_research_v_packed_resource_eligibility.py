#!/usr/bin/env python3
"""V163 exact compact native eligibility through actual resource topology and edge reset receipts."""
from __future__ import annotations
import argparse,json,sys,hashlib
from functools import wraps
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,DIM,data_sha256
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
from ziwago.research.resource_column_archive import pack,unpack,archive_info
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.research.packed_resource_topology import rebind_after_resets
from ziwago.research.packed_resource_eligibility import PackedGainEligibility
from ziwago.research.resource_eligibility import ResourceEligibility
@torch.no_grad()
def run(path,ex,seed):
    import h5py
    rng=np.random.default_rng(seed);inventory=[];rows=[];ticks=0;sprouts=0;prunes=0;refused=0;scalar_updates=0;raw_updates=0;same_final=0;trace_dense=0;trace_packed=0
    with h5py.File(path/"shd_train.h5","r") as f:
        ids=[i for i in range(len(f["labels"])) if i not in ex["train"]]
        for idx in rng.permutation(ids):
            i=int(idx);x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
            if cropped:continue
            syn=GenesisSynapse(DIM,64,USSynapseCfg(density=.35),seed=seed+i);syn.externally_clocked=True;syn.learning_enabled=True;syn.spine_health[syn.mask]=.2
            row=dict(index=i,split="train",speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x))
            if not x[:40].norm() or not x[40:80].norm():continue
            old=None;probe=x[80:100].sum(0).clamp(0,1);state=PackedResourceState(syn.u_syn,syn.mask);trace=PackedGainEligibility(syn.mask);dense_trace=ResourceEligibility(syn.mask)
            for t,p in enumerate(x):
                pre=p.clamp(0,.7);dt=(1.,.1,5.,1e-7)[t%4];gln=(1.,2.,.01)[t%3];syn.glutamine_rate=gln
                before=syn.u_syn.clone();dpre=pre if t%12<6 else torch.zeros_like(pre)
                trace_packed+=trace.step(state,pre,dpre,dt,gln,syn.mask);trace_dense+=syn.u_syn.numel()
                syn.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=True);ticks+=1
                dense_trace.step(before,syn.u_syn,pre,dpre,dt,gln)
                if not torch.equal(trace.materialize(syn.mask),dense_trace.e):raise RuntimeError("actual compact resource eligibility mismatch")
                scalar_updates+=state.step(pre,dt,gln,syn.mask);raw_updates+=syn.u_syn.numel()
                if not torch.equal(state.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32)):raise RuntimeError("actual native packed state mismatch")
                if t not in (39,79,119):continue
                if t in (79,119):
                    before_mask=syn.mask.clone();torch.manual_seed(seed+i+t);coords=[];native=syn._reset_edge_state
                    @wraps(native)
                    def watch(rows,cols,*args,**kw):
                        coords.extend((rows.detach().cpu().long()*syn.n_pre+cols.detach().cpu().long()).tolist())
                        return native(rows,cols,*args,**kw)
                    syn._reset_edge_state=watch
                    try:nprune,nsprout=syn.structural_plasticity(prune_thresh=.3,max_frac=.05,error_level=.5,bdnf=.6,allow_pruning=True,allow_sprouting=True)
                    finally:delattr(syn,"_reset_edge_state")
                    sprouts+=nsprout;prunes+=nprune
                    if int(syn.mask.sum())!=int(before_mask.sum())-nprune+nsprout or len(coords)!=nprune+nsprout:raise RuntimeError("native structural receipt mismatch")
                    if coords:
                        if old is None:raise RuntimeError("missing prior archive")
                        # A stale archive must reject any changed final mask.
                        if not torch.equal(before_mask,syn.mask):
                            try:unpack(old,syn.mask,hashlib.sha256(old).hexdigest())
                            except ValueError:refused+=1
                            else:raise RuntimeError("stale mask archive accepted")
                        receipt=rebind_after_resets(state,before_mask,syn.mask,torch.tensor(coords,dtype=torch.int64));same_final+=receipt["same_final_reset_edges"]
                        trace.rebind(before_mask,syn.mask,torch.tensor(coords,dtype=torch.int64));dense_trace.mask=syn.mask.clone();dense_trace.e.flatten()[torch.tensor(coords,dtype=torch.int64)]=0.
                        if not torch.equal(trace.materialize(syn.mask),dense_trace.e):raise RuntimeError("actual compact reset eligibility mismatch")
                        if not torch.equal(state.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32)):raise RuntimeError("actual resource rebind mismatch")
                else:nsprout=0
                if not torch.equal(trace.drive_jacobian(syn.w_slow+syn.w_fast,probe,syn.mask,syn.stp_gain),dense_trace.drive_jacobian(syn.w_slow+syn.w_fast,probe,syn.stp_gain)):raise RuntimeError("actual packed derivative output mismatch")
                first=pack(syn.u_syn,syn.mask);modal=pack(syn.u_syn,syn.mask,modal=True)
                b=syn.drive(probe[None]).clone()
                for arm,blob in (("first",first),("modal",modal)):
                    restored=unpack(blob,syn.mask,hashlib.sha256(blob).hexdigest())
                    if not torch.equal(restored.view(torch.int32),syn.u_syn.view(torch.int32)):raise RuntimeError("archive mismatch")
                    syn.u_syn.copy_(restored)
                    if not torch.equal(syn.drive(probe[None]),b):raise RuntimeError("native drive changed")
                    rows.append(dict(seed=seed,index=i,tick=t,arm=arm,sprouted=nsprout,packed_state_bytes=state.storage(),packed_trace_bytes=trace.storage(),dense_trace_bytes=dense_trace.e.numel()*8,**archive_info(blob)))
                old=modal
            inventory.append(row)
            if len(inventory)==20:break
    if len(inventory)!=20:raise RuntimeError("insufficient actual recordings")
    return dict(seed=seed,inventory=inventory,actual_native_synapse_ticks=ticks,actual_native_sprouts=sprouts,actual_native_prunes=prunes,same_final_reset_edges=same_final,stale_mask_refusals=refused,scalar_updates=scalar_updates,raw_updates=raw_updates,trace_dense=trace_dense,trace_packed=trace_packed,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2999,3001):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);ex["train"].update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_sprouts"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for t in (39,79,119):
        for arm in ("first","modal"):
            rr=[r for r in rows if r["tick"]==t and r["arm"]==arm]
            metrics[f"{t}:{arm}"]=dict(n=len(rr),raw=sum(r["raw_bytes"] for r in rr),archive=sum(r["archive_bytes"] for r in rr),exceptions=sum(r["exceptions"] for r in rr),dense=sum(r["mode"]=="dense" for r in rr),packed_state_bytes=sum(r["packed_state_bytes"] for r in rr),packed_trace_bytes=sum(r["packed_trace_bytes"] for r in rr),dense_trace_bytes=sum(r["dense_trace_bytes"] for r in rr))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_native_synapse_ticks","actual_native_sprouts","actual_native_prunes","same_final_reset_edges","stale_mask_refusals","scalar_updates","raw_updates","trace_dense","trace_packed")},release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
