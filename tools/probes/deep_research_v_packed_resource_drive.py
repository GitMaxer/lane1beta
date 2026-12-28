#!/usr/bin/env python3
"""V147 combined compact native resource step and direct drive, actual visual source reserve."""
from __future__ import annotations
import argparse,json,sys,hashlib,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from ziwago.research.nmnist_events import event_bins,DIM
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
from ziwago.research.resource_column_archive import pack,unpack,archive_info
from ziwago.research.packed_resource_state import PackedResourceState
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);inventory=[];rows=[];ticks=0;sprouts=0;refused=0;scalar_updates=0;raw_updates=0;drive_calls=0
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            i=str(name);raw=f.read(i);hx=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if hx in hashes or rc["cropped"] or not x[:24].norm() or not x[24:48].norm():continue
            hashes.add(hx);syn=GenesisSynapse(DIM,64,USSynapseCfg(density=.35),seed=seed+len(inventory));syn.externally_clocked=True;syn.learning_enabled=False
            row=dict(index=i,split="Train",sha256=hx,events=rc["events"],input_sha256=data_sha256(x))
            old=None;probe=x[48:64].sum(0).clamp(0,1);state=PackedResourceState(syn.u_syn,syn.mask)
            for t,p in enumerate(x):
                pre=p.clamp(0,.7);dt=(1.,.1,5.,1e-7)[t%4];gln=(1.,2.,.01)[t%3];syn.glutamine_rate=gln
                native=syn.drive(pre[None]);packed=state.drive(pre[None],syn.w_slow,syn.w_fast,syn.mask,syn.stp_gain);drive_calls+=1
                if not torch.equal(native.view(torch.int32),packed.view(torch.int32)):raise RuntimeError("actual compact drive mismatch")
                syn.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=False);ticks+=1
                scalar_updates+=state.step(pre,dt,gln,syn.mask);raw_updates+=syn.u_syn.numel()
                if not torch.equal(state.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32)):raise RuntimeError("actual native packed state mismatch")
                if t not in (23,47,71):continue
                if t in (47,71):
                    before_mask=syn.mask.clone();syn.learning_enabled=True;torch.manual_seed(seed+len(inventory)*100+t)
                    nprune,nsprout=syn.structural_plasticity(max_frac=.05,error_level=.5,bdnf=.6,allow_pruning=False,allow_sprouting=True);syn.learning_enabled=False;sprouts+=nsprout
                    if nprune or int(syn.mask.sum())!=int(before_mask.sum())+nsprout:raise RuntimeError("native structural receipt mismatch")
                    if nsprout:
                        if old is None:raise RuntimeError("missing prior archive")
                        try:unpack(old,syn.mask,hashlib.sha256(old).hexdigest())
                        except ValueError:refused+=1
                        else:raise RuntimeError("stale mask archive accepted")
                        try:state.validate(syn.mask)
                        except ValueError:pass
                        else:raise RuntimeError("stale packed state accepted")
                    state=PackedResourceState(syn.u_syn,syn.mask)
                else:nsprout=0
                first=pack(syn.u_syn,syn.mask);modal=pack(syn.u_syn,syn.mask,modal=True)
                b=syn.drive(probe[None]).clone()
                for arm,blob in (("first",first),("modal",modal)):
                    restored=unpack(blob,syn.mask,hashlib.sha256(blob).hexdigest())
                    if not torch.equal(restored.view(torch.int32),syn.u_syn.view(torch.int32)):raise RuntimeError("archive mismatch")
                    syn.u_syn.copy_(restored)
                    if not torch.equal(syn.drive(probe[None]),b):raise RuntimeError("native drive changed")
                    rows.append(dict(seed=seed,index=i,tick=t,arm=arm,sprouted=nsprout,packed_state_bytes=state.storage(),**archive_info(blob)))
                old=modal
            inventory.append(row)
            if len(inventory)==20:break
    if len(inventory)!=20:raise RuntimeError("insufficient actual recordings")
    return dict(seed=seed,inventory=inventory,actual_native_synapse_ticks=ticks,actual_native_sprouts=sprouts,stale_mask_refusals=refused,scalar_updates=scalar_updates,raw_updates=raw_updates,actual_native_drive_calls=drive_calls,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2731,2741):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_sprouts"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for t in (23,47,71):
        for arm in ("first","modal"):
            rr=[r for r in rows if r["tick"]==t and r["arm"]==arm]
            metrics[f"{t}:{arm}"]=dict(n=len(rr),raw=sum(r["raw_bytes"] for r in rr),archive=sum(r["archive_bytes"] for r in rr),exceptions=sum(r["exceptions"] for r in rr),dense=sum(r["mode"]=="dense" for r in rr),packed_state_bytes=sum(r["packed_state_bytes"] for r in rr))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_native_synapse_ticks","actual_native_sprouts","stale_mask_refusals","scalar_updates","raw_updates","actual_native_drive_calls")},release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
