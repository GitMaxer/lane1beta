#!/usr/bin/env python3
"""V150 compact resource step plus actual native HomeostaticController mutation."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import event_bins,DIM
from ziwago.config import HomeostasisCfg,USNeuronCfg,USSynapseCfg,ZoneCfg
from ziwago.cortex.column import CorticalColumn
from ziwago.homeostasis.controller import HomeostaticController
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);inventory=[];rows=[];ticks=0;calls=0;dense=packed=0;modes={"depression":0,"potentiation":0,"hold":0}
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);col=CorticalColumn(zcfg=ZoneCfg(name="SENS",g=.5,n_neurons=32,n_pv=8,n_sst=8,n_vip=8),n_in=32,n_fb=32,ncfg=USNeuronCfg(stochastic=False),scfg=USSynapseCfg(density=.6),seed=seed+len(inventory));col.reset_state(1)
            syn=[col.w_ff,col.w_fb,col.w_rec];states=[PackedResourceState(s.u_syn,s.mask) for s in syn];cfg=HomeostasisCfg(wnorm_every=0,sigma_control_smoothing=1.);ctl=HomeostaticController(cfg)
            for t,pre in enumerate(x):
                pre=pre.clamp(0,.7)
                for s,p in zip(syn,states,strict=True):
                    s.advance_time(1.,s_pre=pre,decay_weights=False,plasticity_enabled=False,spend_resource=True);ticks+=1;packed+=p.step(pre,1.,float(getattr(s,"glutamine_rate",1.)),s.mask);dense+=s.u_syn.numel()
                    if not torch.equal(s.u_syn.view(torch.int32),p.materialize(s.mask).view(torch.int32)):raise RuntimeError("native resource tick differs")
                if t%6==5:
                    sigma=(.4,1.5,cfg.target_sigma)[(t//6)%3];dt=(1.,8.,16.)[(t//6)%3]
                    report=ctl.regulate([col],sigma=float(sigma),dt_ms=dt,allow_weight_updates=False,allow_met_gain_updates=False);calls+=1
                    mode="depression" if report["depression"] else "potentiation" if report["potentiation"] else "hold";modes[mode]+=1
                    elapsed=dt/cfg.regulation_reference_dt_ms;factor=float(cfg.u_syn_depression_factor)**elapsed if mode=="depression" else float(cfg.u_syn_potentiation_rate)*elapsed
                    for s,p in zip(syn,states,strict=True):
                        packed+=p.regulate(mode,factor,s.mask);dense+=s.u_syn.numel()*(mode!="hold")
                        if not torch.equal(s.u_syn.view(torch.int32),p.materialize(s.mask).view(torch.int32)):raise RuntimeError("actual native regulator resource mismatch")
                    rows.append(dict(seed=seed,index=name,tick=t,mode=mode,dt=dt,sigma=float(sigma),factor=factor))
            inventory.append(dict(index=name,split="Train",sha256=h,events=rc["events"],input_sha256=data_sha256(x)))
            if len(inventory)==8:break
    return dict(seed=seed,inventory=inventory,actual_native_synapse_ticks=ticks,actual_native_regulator_calls=calls,mode_counts=modes,dense_positions=dense,packed_positions=packed,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    for seed in (2777,2789):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_regulator_calls"],flush=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    s=dict(counts={k:sum(r[k] for r in runs) for k in ("actual_native_synapse_ticks","actual_native_regulator_calls","dense_positions","packed_positions")},mode_counts={m:sum(r["mode_counts"][m] for r in runs) for m in ("depression","potentiation","hold")},release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
