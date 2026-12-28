#!/usr/bin/env python3
"""V25 actual native batched gated local eligibility plus age-density shift."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.batch_credit_factors import batch_factors,batch_hom,rank_approx
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research_v_factor_credit import capture


def native_batch(seed,batch,mode):
    syn=GenesisSynapse(8,8,USSynapseCfg(density=.75,eta=.02),seed=seed);syn.externally_clocked=True
    n=USNeuronPool(8,USNeuronCfg(stochastic=False,theta=-65.));n.reset_state(batch)
    g=torch.Generator().manual_seed(seed*1009+batch)
    rows=[]
    for i in range(6):
        pre=(torch.rand(batch,8,generator=g)>.55).float()
        for row in pre:
            if not row.any():row[i%8]=1.
        drive=syn.drive(pre);zero=torch.zeros_like(drive);out=n.step(drive,zero,zero)
        syn.advance_time(s_pre=pre,s_post=out.s,decay_weights=False);aged=syn.eligibility.clone()
        ach=(.2,.5,.8)[i%3];sleep=i%2==1
        gate=None
        if mode in ("broadcast","sample"):
            size=1 if mode=="broadcast" else batch
            gate=(torch.rand(size,8,generator=g),torch.rand(size,8,generator=g))
            gate[0][:,i%8]=0.;gate[1][:,(i+2)%8]=0.
        if mode=="closed":
            gate=(torch.zeros(1,8),torch.ones(1,8))
        l,r,a=batch_factors(pre,out.error,out.s,syn.z_pre,syn.theta_m,ach=ach,sleep_phase=sleep,transmission_gate=gate)
        hom=batch_hom(l,r,syn.mask)
        exact=aged.clone().add_(hom,alpha=a)
        syn.learn(out.error,pre,out.s,f_mod=.7,da_phasic=0.,dt=0.,ach=ach,sleep_phase=sleep,transmission_gate=gate)
        if not torch.equal(exact,syn.eligibility):raise RuntimeError("actual batch factor aged-add mismatch")
        if mode=="closed" and not torch.equal(aged,syn.eligibility):raise RuntimeError("closed pre gate created eligibility")
        actual=syn.eligibility.double()-aged.double()
        # Counterfactual outer-product-of-means, demonstrates loss of
        # aligned sample information; no native write in this arm.
        wrong=(l.mean(0)[:,None]@r.mean(0)[None])*syn.mask*a
        norm=float(actual.norm())
        for rank in (1,2,4,8):
            ul,vr,spectrum=rank_approx(l,r,rank)
            estimate=(ul.T@vr)*syn.mask*a
            err=float((estimate.double()-actual).norm())
            if rank>=batch and not torch.allclose(estimate.double(),actual,rtol=3e-5,atol=2e-6):
                raise RuntimeError("full batch rank approximation lost actual credit")
            rows.append(dict(seed=seed,batch=batch,gate=mode,event=i,ach=ach,sleep=sleep,
                native_norm=norm,exact_aged_add=True,rank=rank,
                actual_factor_bytes=4*batch*16+8,svd_factor_bytes=4*rank*16+8,dense_increment_bytes=256,
                absolute_error=float((estimate.double()-actual).abs().max()),
                relative_error=err/norm if norm else None,
                wrong_mean_relative_error=float((wrong.double()-actual).norm())/norm if norm else None,
                masked_norm=float(estimate[~syn.mask].norm()),observed_spikes=int(out.s.sum()),
                spectrum=spectrum.tolist(),left=l.tolist(),right=r.tolist(),native_increment=actual.tolist(),
                actual_after_sha256=data_sha256(syn.eligibility)))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[641,643,647,653,659]);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error("unique seeds")
    torch.set_num_threads(1);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    rows=[r for s in a.seeds for b in (1,2,4) for mode in ("none","broadcast","sample","closed") for r in native_batch(s,b,mode)]
    summary={}
    for b in (1,2,4):
        for rank in (1,2,4,8):
            rr=[r for r in rows if r["batch"]==b and r["rank"]==rank and r["native_norm"]>0]
            summary[f"{b}:{rank}"]=dict(n=len(rr),mean_relative_error=sum(r["relative_error"] for r in rr)/len(rr),
                max_relative_error=max(r["relative_error"] for r in rr),
                mean_wrong_mean_error=sum(r["wrong_mean_relative_error"] for r in rr)/len(rr),
                exact_factor_payload_bytes=rr[0]["actual_factor_bytes"],svd_factor_payload_bytes=rr[0]["svd_factor_bytes"],
                max_absolute_error=max(r["absolute_error"] for r in rr))
    rr=[r for r in rows if r["rank"]==1]
    raw=dict(seeds=a.seeds,native_events=len(rr),batch_sample_steps=sum(r["batch"] for r in rr),local_ticks=len(rr),
        exact_aged_adds=sum(r["exact_aged_add"] for r in rr),closed_zero=sum(r["gate"]=="closed" and r["native_norm"]==0 for r in rr),
        masked_delta_max=max(r["masked_norm"] for r in rows),metrics=summary,release_permitted=False)
    (d/"batch_summary.json").write_text(json.dumps(raw,indent=2,allow_nan=False)+"\n")
    with (d/"batch_receipts.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    # Fresh time-density stress; no learned parameter and no reward-time
    # hint to policy. Use target ages across nearly whole physical horizon.
    stress=[];receipts=[]
    for seed in (661,673,677):
        for family in range(3):
            for age in (2,16,40,80,112):
                for events in (5,8):
                    rr,receipt=capture(seed,family,age,adjacent=True,n_events=events)
                    stress.extend([r|{"event_density":events} for r in rr]);receipts.append(receipt)
    by={}
    for age in (2,16,40,80,112):
        for density in (5,8):
            for arm in ("first","recent","spread","hash","all"):
                q=[r for r in stress if r["age"]==age and r["event_density"]==density and r["arm"]==arm]
                by[f"{age}:{density}:{arm}"]=dict(n=len(q),covered=sum(r["covered"] for r in q),bytes=q[0]["bytes"],
                    mean_error=sum(r["relative_error"] for r in q)/len(q))
    s=dict(fixtures=len(receipts),native_events=sum(len(r["events"]) for r in receipts),
        local_ticks=sum(r["local_ticks"] for r in receipts),all_missing_abstained=all(r["no_false_missing"] for r in stress),metrics=by)
    (d/"density_summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
    with (d/"density_receipts.jsonl").open("w") as f:
        for r in receipts:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print(raw)
    print("density",s["fixtures"],s["native_events"],s["local_ticks"])
if __name__=="__main__":main()
