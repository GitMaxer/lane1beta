#!/usr/bin/env python3
"""V24 actual singleton native factor witness and bounded timestamp lookup."""
from __future__ import annotations
import argparse,csv,json,math,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.factor_credit_log import witness_singleton,reconstruct,FactorCreditLog
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research_v_cascading_credit import AGES,HORIZON

POLICIES=("first","recent","spread","hash","all")


def capture(seed,family,age,*,adjacent=False,n_events=5):
    g=torch.Generator().manual_seed(seed*100003+family*1009+age*7)
    syn=GenesisSynapse(8,8,USSynapseCfg(density=.75,eta=.02),seed=seed);syn.externally_clocked=True
    neurons=USNeuronPool(8,USNeuronCfg(stochastic=False,theta=-65.));neurons.reset_state(1)
    target=HORIZON-age
    pool=[t for t in range(1,HORIZON) if t!=target]
    if adjacent:
        forced=target+1 if family%2 else target-1
        pool.remove(forced);distract=[forced]+[pool[i] for i in torch.randperm(len(pool),generator=g)[:n_events-2].tolist()]
    else:
        pool=[t for t in pool if abs(t-target)>=8]
        distract=[pool[i] for i in torch.randperm(len(pool),generator=g)[:n_events-1].tolist()]
    ticks=sorted([target,*distract]);patterns={t:(torch.rand(1,8,generator=g)>.55).float() for t in ticks}
    for t,p in patterns.items():
        if not p.any():p[0,t%8]=1
    banks={p:FactorCreditLog(syn.mask,capacity=n_events if p=="all" else 3,
                             policy="recent" if p=="all" else p) for p in POLICIES}
    mask=syn.mask.clone();events=[];target_delta=None
    for t in range(1,HORIZON+1):
        if t not in patterns:
            syn.advance_time(decay_weights=False);continue
        pre=patterns[t];drive=syn.drive(pre);zero=torch.zeros_like(drive)
        out=neurons.step(drive,zero,zero)
        syn.advance_time(s_pre=pre,s_post=out.s,decay_weights=False)
        aged=syn.eligibility.clone()
        ach=(.2,.5,.8)[(family+t)%3]
        sleep=bool((family+t)%5==0)
        left,right,alpha=witness_singleton(pre,out.error,out.s,syn.z_pre,syn.theta_m,ach=ach,sleep_phase=sleep)
        # Exact source arithmetic oracle includes already-aged FP32 state.
        hom=(left[:,None]@right[None,:])*mask
        expected=aged.clone().add_(hom,alpha=alpha)
        syn.learn(out.error,pre,out.s,f_mod=.7,da_phasic=0.,dt=0.,ach=ach,sleep_phase=sleep)
        if not torch.equal(syn.eligibility,expected):
            raise RuntimeError("actual native singleton eligibility addition differs from witness")
        actual=syn.eligibility.double()-aged.double()
        direct=reconstruct(left,right,alpha,mask).double()
        # Persisted FP32 alpha may differ from original Python scalar.
        stored=reconstruct(left,right,float(torch.tensor(alpha,dtype=torch.float32)),mask).double()
        if not torch.allclose(actual,stored,rtol=3e-5,atol=2e-6):
            raise RuntimeError("compact factor increment excessive error")
        if t==target:target_delta=actual.clone()
        for bank in banks.values():bank.observe(t,left,right,alpha,mask)
        events.append(dict(tick=t,target=t==target,left=left.tolist(),right=right.tolist(),alpha=alpha,
                           ach=ach,sleep_phase=sleep,actual_increment=actual.tolist(),
                           exact_aged_add=True,isolated_error=float((actual-direct).abs().max()),
                           stored_error=float((actual-stored).abs().max()),native_after_sha256=data_sha256(syn.eligibility)))
    if not target_delta.norm():raise RuntimeError("eventless target")
    # Full Log query of a known empty tick: test every missing query, never
    # select the closest timestamp. Last event is at most 127.
    absent=next(t for t in range(1,max(ticks)) if t not in ticks)
    rows=[]
    for arm,bank in banks.items():
        answer=bank.query(target,mask);missing=bank.query(absent,mask)
        if missing is not None:raise RuntimeError("fabricated missing event")
        if answer is not None and not torch.allclose(answer.double(),target_delta,rtol=3e-5,atol=2e-6):
            raise RuntimeError("wrong time or excessive factor error")
        relative=1. if answer is None else float((answer.double()-target_delta).norm()/target_delta.norm())
        rows.append(dict(seed=seed,family=family,age=age,adjacent=adjacent,arm=arm,
                         capacity=bank.capacity,bytes=bank.byte_count(),covered=answer is not None,
                         no_false_missing=True,relative_error=relative,stored_ticks=sorted(t for t in bank.ticks.tolist() if t)))
    native=syn.eligibility.clone().double()
    return rows,dict(seed=seed,family=family,age=age,adjacent=adjacent,events=events,mask=mask.tolist(),
                     target=target,absent=absent,actual_target=target_delta.tolist(),native_state=native.tolist(),
                     local_ticks=HORIZON,native_neuron_steps=n_events)


def run(seeds,families):
    rows=[];receipts=[]
    for seed in seeds:
        for f in range(families):
            for a in AGES:
                for adjacent in (False,True):
                    rr,receipt=capture(seed,f,a,adjacent=adjacent)
                    rows.extend(rr);receipts.append(receipt)
    summary={}
    for arm in POLICIES:
        for adjacent in (False,True):
            rr=[r for r in rows if r["arm"]==arm and r["adjacent"]==adjacent]
            kept=[r for r in rr if r["covered"]]
            summary[f"{arm}:{adjacent}"]=dict(n=len(rr),covered=len(kept),bytes=rr[0]["bytes"],
                expected_abstention=len(rr)-len(kept),false_missing=sum(not r["no_false_missing"] for r in rr),
                mean_relative_error_including_abstain=sum(r["relative_error"] for r in rr)/len(rr),
                max_retained_relative_error=max((r["relative_error"] for r in kept),default=None))
    return dict(seeds=seeds,families=families,fixtures=len(receipts),events=sum(len(r["events"]) for r in receipts),
                local_ticks=sum(r["local_ticks"] for r in receipts),max_stored_error=max(e["stored_error"] for r in receipts for e in r["events"]),
                exact_aged_adds=sum(e["exact_aged_add"] for r in receipts for e in r["events"]),metrics=summary,release_permitted=False),rows,receipts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[607,613,617,619,631])
    p.add_argument("--families",type=int,default=5)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or not 1<=a.families<=20:p.error("valid disjoint seeds and family count required")
    torch.set_num_threads(1)
    summary,rows,receipts=run(a.seeds,a.families);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    with (d/"holdout.csv").open("w") as f:
        # Keep stored timestamps as explicit JSON cell, no hidden history.
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    with (d/"native_receipts.jsonl").open("w") as f:
        for r in receipts:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print(summary)
if __name__=="__main__":main()
