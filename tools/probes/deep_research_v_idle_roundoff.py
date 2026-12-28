#!/usr/bin/env python3
"""V37 native existing advance_idle vs explicit tick and follow-up credit."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.idle_roundoff import measure_bound

FIELDS=("eligibility","tag","z_pre","z_post","r_err","r_pre","spine_age","spine_health","u_syn","w_slow","w_fast")

@torch.no_grad()
def run(seed,mode,steps,plastic):
    syn=GenesisSynapse(8,8,USSynapseCfg(density=.75,eta=.02),seed=seed);syn.externally_clocked=True
    syn.enable_het_syn=mode=="het"
    neuron=USNeuronPool(8,USNeuronCfg(stochastic=False,theta=-65.));neuron.reset_state(1)
    g=torch.Generator().manual_seed(seed*1009)
    for _ in range(5):
        pre=(torch.rand(1,8,generator=g)>.5).float();drive=syn.drive(pre);zero=torch.zeros_like(drive);out=neuron.step(drive,zero,zero)
        syn.advance_time(s_pre=pre,s_post=out.s,decay_weights=False);syn.learn(out.error,pre,out.s,f_mod=.7,da_phasic=0.,dt=0.)
    if mode=="floor":
        ij=syn.mask.nonzero()[0];syn.u_syn[ij[0],ij[1]]=.01 # explicit disposable boundary fixture
    before=export_runtime_tree(syn);nb=export_runtime_tree(neuron);anchor=data_sha256(before)
    fields=FIELDS+tuple(k for k in ("tau_syn_het","het_trace","pre_silence_ticks","pre_isi_ema") if mode=="het" and isinstance(getattr(syn,k,None),torch.Tensor))
    initial={k:getattr(syn,k).clone() for k in fields}
    results={}
    for arm in ("unit","idle"):
        load_runtime_tree(syn,before,_reuse_current_tensors=True,_remove_missing_attributes=True)
        load_runtime_tree(neuron,nb,_reuse_current_tensors=True,_remove_missing_attributes=True)
        if data_sha256(export_runtime_tree(syn))!=anchor:raise RuntimeError("unmatched native clone")
        if arm=="unit":
            for _ in range(steps):syn.advance_time(1.,decay_weights=plastic,plasticity_enabled=plastic,spend_resource=False)
        else:syn.advance_idle(float(steps),decay_weights=plastic,plasticity_enabled=plastic,per_tick_ms=1.)
        idle_hash=data_sha256(export_runtime_tree(syn))
        state={k:getattr(syn,k).clone() for k in fields}
        # Real next sensory and signed native update, identical input and
        # neuron initial state; no fabricated elapsed whole-organism ticks.
        pre=torch.tensor([[1.,0.,1.,0.,0.,1.,0.,1.]])
        drive=syn.drive(pre);zero=torch.zeros_like(drive);out=neuron.step(drive,zero,zero)
        syn.advance_time(s_pre=pre,s_post=out.s,decay_weights=False)
        syn.learn(out.error,pre,out.s,f_mod=.7,da_phasic=.5,dt=0.)
        results[arm]=dict(idle_hash=idle_hash,fields=state,drive=drive.clone(),spikes=out.s.clone(),
                          weights=syn.w.clone(),post_hash=data_sha256(export_runtime_tree(syn)))
    a,b=results["unit"],results["idle"]
    components={k:dict(exact=torch.equal(a["fields"][k],b["fields"][k]),
                       max_abs=float((a["fields"][k].double()-b["fields"][k].double()).abs().max())) for k in fields}
    bounds={}
    for k,tau in (("eligibility",1000.),("tag",2000.),("z_pre",syn.cfg.tau_x),("z_post",syn.cfg.tau_x),("r_err",500.),("r_pre",500.)):
        if not plastic and k in ("eligibility","tag"):continue
        bounds[k]=measure_bound(initial[k],a["fields"][k],steps,tau)
        if not bounds[k]["within"]:raise RuntimeError("scalar decay bound not satisfied")
    return dict(seed=seed,mode=mode,steps=steps,plastic=plastic,whole_idle_exact=a["idle_hash"]==b["idle_hash"],
                whole_after_exact=a["post_hash"]==b["post_hash"],spikes_exact=torch.equal(a["spikes"],b["spikes"]),
                drive_max_abs=float((a["drive"]-b["drive"]).abs().max()),weights_max_abs=float((a["weights"]-b["weights"]).abs().max()),
                components=components,bounds=bounds,actual_local_unit_ticks=steps,actual_idle_api_calls=1,actual_idle_internal_advance_calls=2 if mode=="floor" and steps>1 else 1,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[977,983,991])
    p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);directory=a.output_dir;directory.mkdir(parents=True,exist_ok=True)
    rows=[run(s,m,n,p) for s in a.seeds for m in ("ordinary","floor","het") for n in (1,2,8,32,128) for p in (False,True)]
    with (directory/"receipts.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    summary={}
    for m in ("ordinary","floor","het"):
        for n in (1,2,8,32,128):
            rr=[r for r in rows if r["mode"]==m and r["steps"]==n]
            summary[f"{m}:{n}"]=dict(n=len(rr),whole_idle_exact=sum(r["whole_idle_exact"] for r in rr),whole_after_exact=sum(r["whole_after_exact"] for r in rr),
                spikes_exact=sum(r["spikes_exact"] for r in rr),max_drive_difference=max(r["drive_max_abs"] for r in rr),
                max_weights_difference=max(r["weights_max_abs"] for r in rr),max_eligibility_difference=max(r["components"]["eligibility"]["max_abs"] for r in rr))
    (directory/"summary.json").write_text(json.dumps(dict(seeds=a.seeds,matched_pairs=len(rows),actual_unit_idle_ticks=sum(r["actual_local_unit_ticks"] for r in rows),
        scalar_bounds=sum(len(r["bounds"]) for r in rows),scalar_bounds_passed=sum(v["within"] for r in rows for v in r["bounds"].values()),metrics=summary,release_permitted=False),indent=2,allow_nan=False)+"\n")
    print(summary)
if __name__=="__main__":main()
