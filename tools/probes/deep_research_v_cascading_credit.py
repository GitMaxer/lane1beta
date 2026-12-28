#!/usr/bin/env python3
"""V22 measured GenesisSynapse event increments and delay-selective decoding."""
from __future__ import annotations
import argparse,csv,json,math,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.research.cascading_credit import CreditTraceBank,fit_age_readout

AGES=(16,40,80);ARMS=("native_fit","parallel","cascade")
HORIZON=128


def tournament(seed, family, age, regime):
    """Same actual owner/event stream for every detached comparator.

    A target at known experiment age and 4 distractors. Heldout near
    distractors are a deliberate ambiguity challenge, not training data.
    Synaptic clock advances every tick, neuron pool only at event seam.
    """
    g=torch.Generator().manual_seed(seed*100003+family*1009+age*7)
    syn=GenesisSynapse(8,8,USSynapseCfg(density=.75,eta=.02),seed=seed)
    syn.externally_clocked=True
    neurons=USNeuronPool(8,USNeuronCfg(stochastic=False,theta=-65.))
    neurons.reset_state(1)
    target_tick=HORIZON-age
    pool=[t for t in range(1,HORIZON) if t!=target_tick]
    if regime=="separated":
        pool=[t for t in pool if abs(t-target_tick)>=8]
        distract=[pool[i] for i in torch.randperm(len(pool),generator=g)[:4].tolist()]
    elif regime=="adjacent":
        forced=target_tick+1 if family%2 else target_tick-1
        pool.remove(forced)
        distract=[forced]+[pool[i] for i in torch.randperm(len(pool),generator=g)[:3].tolist()]
    else:raise ValueError("invalid distractor regime")
    event_ticks=sorted([target_tick,*distract])
    patterns={t:(torch.rand(1,8,generator=g)>.55).float() for t in event_ticks}
    for t,p in patterns.items():
        if not p.any():p[0,t%8]=1.
    banks={"parallel":CreditTraceBank((8,8),mode="parallel",taus=(4.,12.,32.,96.,256.)),
           "cascade":CreditTraceBank((8,8),mode="cascade",taus=(16.,))}
    increment_rows=[];target=None;raw_oracle=torch.zeros((8,8),dtype=torch.float64)
    spikes=0;eventless=0
    for t in range(1,HORIZON+1):
        if t in patterns:
            pre=patterns[t];drive=syn.drive(pre);zero=torch.zeros_like(drive)
            out=neurons.step(drive,zero,zero)
            syn.advance_time(s_pre=pre,s_post=out.s,decay_weights=False)
            aged=syn.eligibility.clone()
            syn.learn(out.error,pre,out.s,f_mod=.7,da_phasic=0.,dt=0.)
            delta=syn.eligibility.double()-aged.double()
            if not torch.isfinite(delta).all() or bool(delta[~syn.mask].count_nonzero()):
                raise RuntimeError("invalid actual native increment")
            if not delta.count_nonzero():eventless+=1
            if t==target_tick:target=delta.clone()
            spike_count=int(out.s.sum());spikes+=spike_count
            raw_oracle.add_(delta,alpha=math.exp(-(HORIZON-t)/1000.))
            increment_rows.append(dict(tick=t,target=t==target_tick,spikes=spike_count,
                                       pre=pre.tolist(),error=out.error.tolist(),increment=delta.tolist(),
                                       increment_sha256=data_sha256(delta)))
            for bank in banks.values():bank.update(t,delta)
        else:syn.advance_time(decay_weights=False)
    for bank in banks.values():bank.update(HORIZON)
    if target is None:raise RuntimeError("missing actual target event")
    if target.norm()==0:raise RuntimeError("zero target eligibility in fixture")
    # FP32 native multiply accumulation vs FP64 oracle; report the
    # measured roundoff rather than claim byte equality.
    native=syn.eligibility.detach().clone().double()
    max_reconstruction=float((native-raw_oracle).abs().max())
    if not torch.allclose(native,raw_oracle,rtol=2e-5,atol=2e-6):
        raise RuntimeError("native trace aging/observed increment mismatch")
    state={"native_fit":native[None],"parallel":banks["parallel"].state,"cascade":banks["cascade"].state}
    mask=syn.mask.clone()
    if any(v[:,~mask].count_nonzero() for v in state.values()):
        raise RuntimeError("shadow introduced masked contact support")
    digest=data_sha256(export_runtime_tree(syn))
    # Actual stock reward from the same existing trace. Do not assign the
    # shadow trace to the native owner or use the signed oracle to teach.
    w=syn.w.clone();syn.learn(torch.zeros(1,8),torch.zeros(1,8),torch.zeros(1,8),f_mod=.7,da_phasic=1.,dt=0.)
    native_reward_delta=syn.w-w
    if native_reward_delta[~mask].count_nonzero():raise RuntimeError("masked native reward update")
    return dict(seed=seed,family=family,age=age,regime=regime,events=increment_rows,
                target=target,state=state,native_reconstruction_error=max_reconstruction,
                target_norm=float(target.norm()),spikes=spikes,eventless=eventless,
                stock_reward_delta_norm=float(native_reward_delta.norm()),
                before_reward_sha256=digest,after_reward_sha256=data_sha256(export_runtime_tree(syn)),
                synaptic_ticks=HORIZON,neuron_steps=5,
                native_reward_calls=1,mask=mask)


def metrics(pred, target, mask):
    err=pred-target
    return dict(relative_error=float(err.norm()/target.norm()),
                cosine=float(torch.nn.functional.cosine_similarity(pred.flatten()[None],target.flatten()[None])),
                off_target_norm=float(pred[(target.abs()<1e-8)&mask].norm()/target.norm()),
                masked_norm=float(pred[~mask].norm()))


def run(train_seeds,test_seeds,train_families,test_families,robust=False):
    if (set(train_seeds)&set(test_seeds) or len(set(train_seeds))!=len(train_seeds)
            or len(set(test_seeds))!=len(test_seeds)):raise ValueError("seed split leakage")
    train=[tournament(s,f,a,regime) for s in train_seeds for f in range(train_families) for a in AGES for regime in (("separated","adjacent") if robust else ("separated",))]
    models={arm:fit_age_readout([(r["age"],r["state"][arm],r["target"]) for r in train],relative_weighting=robust) for arm in ARMS}
    fit={arm:{"ages":model.ages,"coeffs":model.coeffs.tolist(),"ridge":model.ridge} for arm,model in models.items()}
    heldout=[tournament(s,f,a,regime) for s in test_seeds
             for f in range(test_families) for a in AGES for regime in ("separated","adjacent")]
    rows=[];receipts=[]
    for split,data in (("train",train),("heldout",heldout)):
        for r in data:
            receipts.append({k:v for k,v in r.items() if k not in ("target","state","mask")}|
                            {"split":split,"mask":r["mask"].tolist(),
                             "state_sha256":{a:data_sha256(v) for a,v in r["state"].items()},
                             "target_sha256":data_sha256(r["target"])})
            if split!="heldout":continue
            for arm in ARMS:
                pred=models[arm].predict(r["state"][arm],age=r["age"])
                rows.append(dict(seed=r["seed"],family=r["family"],age=r["age"],regime=r["regime"],
                                 arm=arm,state_bytes=256 if arm=="native_fit" else 2560,
                                 **metrics(pred,r["target"],r["mask"])))
            naive=r["state"]["native_fit"][0]*math.exp(r["age"]/1000.)
            rows.append(dict(seed=r["seed"],family=r["family"],age=r["age"],regime=r["regime"],
                             arm="native_age_normalized",state_bytes=256,**metrics(naive,r["target"],r["mask"])))
    grouped={}
    for regime in ("separated","adjacent"):
        for age in AGES:
            for arm in (*ARMS,"native_age_normalized"):
                rr=[r for r in rows if r["regime"]==regime and r["age"]==age and r["arm"]==arm]
                grouped[f"{regime}:{age}:{arm}"]={"n":len(rr),**{k:sum(r[k] for r in rr)/len(rr)
                    for k in ("relative_error","cosine","off_target_norm","masked_norm")}}
    summary=dict(relative_calibration=robust,train_seeds=train_seeds,test_seeds=test_seeds,train_trajectories=len(train),heldout_trajectories=len(heldout),
        observed_native_events=sum(r["neuron_steps"] for r in receipts),
        synaptic_ticks=sum(r["synaptic_ticks"] for r in receipts),native_reward_calls=sum(r["native_reward_calls"] for r in receipts),
        eventless_increments=sum(r["eventless"] for r in receipts),max_native_reconstruction_error=max(r["native_reconstruction_error"] for r in receipts),
        dynamic_trace_bytes={"native_FP32":256,"parallel_FP64":2560,"cascade_FP64":2560},
        readout_coeffs=fit,metrics=grouped,release_permitted=False)
    return summary,rows,receipts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-seeds",type=int,nargs="+",default=[487,491,499])
    p.add_argument("--test-seeds",type=int,nargs="+",default=[503,509,521])
    p.add_argument("--train-families",type=int,default=5)
    p.add_argument("--test-families",type=int,default=4)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--robust",action="store_true")
    a=p.parse_args()
    if min(a.train_families,a.test_families)<1:p.error("positive family count")
    torch.set_num_threads(1)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    summary,rows,receipts=run(a.train_seeds,a.test_seeds,a.train_families,a.test_families,a.robust)
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    with (d/"holdout.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    with (d/"native_receipts.jsonl").open("w") as f:
        for r in receipts:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="metrics"},indent=2),flush=True)


if __name__=="__main__":main()
