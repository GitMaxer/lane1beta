#!/usr/bin/env python3
"""V30 actual native EC time trajectories, matched-state detached LIF topology."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.temporal_order_bank import TemporalOrderBank,select_readout,predict_readout
from ziwago.research.lif_memory_shadow import FourLIFMemoryShadow
from tools.probes.deep_research_v_temporal_order import norm

D=32
BASE_MOTIFS={"lif_cut":0.,"lif_weak":.12,"lif_strong":.30}


@torch.no_grad()
def run(seed,gated=False):
    motifs=BASE_MOTIFS|({"lif_weak_gated":.12,"lif_strong_gated":.30} if gated else {})
    arms=("native","antisymmetric","bag",*motifs)
    g=torch.Generator().manual_seed(seed)
    a0=norm(torch.randn(D,generator=g));b0=torch.randn(D,generator=g);b0=norm(b0-a0*torch.dot(a0,b0))
    owner=DualHippocampus(HippocampusCfg(n_ec=D,n_dg=96,n_ca3=64),input_dim=D,seed=seed)
    owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot);alphas=owner.laplace.alphas.clone()
    features={arm:[] for arm in arms};rows=[];ticks=0;motif_stats={a:{"total_spikes":0,"silent_spikes":0,"silent_ticks":0,"max_abs_membrane":0.,"max_final_silent_spikes":0} for a in motifs}
    trajectories=0
    for family in range(20):
        split="train" if family<10 else "heldout";delays=(0,8,32) if split=="train" else (0,8,32,128)
        a=norm(a0+.9*norm(torch.randn(D,generator=g)));b=norm(b0+.9*norm(torch.randn(D,generator=g)))
        gap=(1,4,12)[family%3];middle=[.35*norm(torch.randn(D,generator=g)) for _ in range(gap)]
        noisy=family%2==0
        tail=[.35*norm(torch.randn(D,generator=g)) if noisy and t%5==0 else torch.zeros(D) for t in range(max(delays))]
        bags={d:a+b+sum(middle,torch.zeros(D))+sum(tail[:d],torch.zeros(D)) for d in delays}
        for order in (0,1):
            if load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True) is not owner or data_sha256(export_runtime_tree(owner))!=base:
                raise RuntimeError("native owner rollback mismatch")
            anti=TemporalOrderBank(D,alphas)
            banks={key:FourLIFMemoryShadow(D,feedback=f,input_gated=key.endswith("_gated")) for key,f in motifs.items()}
            if any(bank.state_bytes()!=owner.laplace.state.numel()*4 for bank in banks.values()):raise RuntimeError("state budget mismatch")
            first,second=(a,b) if order==0 else (b,a);stream=[first,*middle,second,*tail]
            trajectories+=1
            for k,x in enumerate(stream):
                old=owner.laplace.state.clone();clock=owner.tick_n;subclock=owner.episodic.tick_n
                active=bool(x.norm())
                out=owner.tick(x,ach=.5,adenosine=.1,learn=False,token_event=active)
                if owner.tick_n!=clock+1 or owner.episodic.tick_n!=subclock+1 or not torch.equal(out.laplace_state,alphas*old+x[None,None,:]):
                    raise RuntimeError("native actual temporal tick mismatch")
                ticks+=1;anti.step(x[None])
                states={"native":out.laplace_state,"antisymmetric":anti.state}
                for key,bank in banks.items():
                    states[key]=bank.step(x)
                    stat=motif_stats[key];spikes=int(bank.s.sum())
                    stat["total_spikes"]+=spikes
                    stat["max_abs_membrane"]=max(stat["max_abs_membrane"],float(bank.u.abs().max()))
                    if not active:
                        stat["silent_ticks"]+=1;stat["silent_spikes"]+=spikes
                        if k==len(stream)-1:stat["max_final_silent_spikes"]=max(stat["max_final_silent_spikes"],spikes)
                d=k-gap-1
                if d in delays:
                    states["bag"]=bags[d].repeat(8,1)
                    rows.append(dict(seed=seed,family=family,split=split,order=order,delay=d,noisy=noisy,first=first.clone(),bag_sha=data_sha256(bags[d])))
                    for arm in arms:features[arm].append(states[arm].flatten().detach().clone())
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("final rollback mismatch")
    pairs={}
    for i,r in enumerate(rows):pairs.setdefault((r["family"],r["delay"]),{})[r["order"]]=i
    for p in pairs.values():
        a,b=p[0],p[1]
        if rows[a]["bag_sha"]!=rows[b]["bag_sha"] or not torch.equal(features["bag"][a],features["bag"][b]):raise RuntimeError("bag mismatch")
    tr=[i for i,r in enumerate(rows) if r["split"]=="train"];te=[i for i,r in enumerate(rows) if r["split"]=="heldout"]
    y=torch.tensor([[1. if r["order"]==0 else -1.] for r in rows]);first=torch.stack([r["first"] for r in rows])
    family=[rows[i]["family"] for i in tr];result=[];calibration={}
    for arm in arms:
        x=torch.stack(features[arm])
        cls,c1=select_readout(x[tr],y[tr],family,classification=True)
        rec,c2=select_readout(x[tr],first[tr],family)
        calibration[arm]=dict(order=c1,recall=c2)
        pred=predict_readout(cls,x[te]).flatten();mem=predict_readout(rec,x[te]);cos=torch.nn.functional.cosine_similarity(mem,first[te],dim=1);mse=(mem-first[te]).square().mean(1)
        for j,i in enumerate(te):
            row=rows[i];inferred=0 if float(pred[j])>=0 else 1
            result.append({k:v for k,v in row.items() if k!="first"}|dict(arm=arm,predicted=inferred,correct=inferred==row["order"],cosine=float(cos[j]),mse=float(mse[j]),state_sha256=data_sha256(x[i])))
    return dict(seed=seed,native_ticks=ticks,trajectories=trajectories,paired_bags=len(pairs),train_rows=len(tr),test_rows=len(te),
                dynamic_bytes=8*D*4,native_alpha_bytes=32,motif_alpha_bytes=16,motif_stats=motif_stats,calibration=calibration,rows=result,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[769,773,787]);p.add_argument("--gated",action="store_true");p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error("unique seeds")
    torch.set_num_threads(1);directory=a.output_dir;directory.mkdir(parents=True,exist_ok=True)
    runs=[];rows=[]
    for seed in a.seeds:
        r=run(seed,a.gated);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["native_ticks"],flush=True)
    metrics={}
    arms=sorted({r["arm"] for r in rows})
    for arm in arms:
        for d in (0,8,32,128):
            for noisy in (False,True):
                rr=[r for r in rows if r["arm"]==arm and r["delay"]==d and r["noisy"]==noisy]
                pp={}
                for r in rr:pp.setdefault((r["seed"],r["family"]),[]).append(r["correct"])
                metrics[f"{arm}:{d}:{noisy}"]=dict(n=len(rr),correct=sum(r["correct"] for r in rr),both_correct=sum(len(v)==2 and all(v) for v in pp.values()),
                    mean_cosine=sum(r["cosine"] for r in rr)/len(rr),mean_mse=sum(r["mse"] for r in rr)/len(rr))
    (directory/"summary.json").write_text(json.dumps(dict(runs=runs,metrics=metrics,release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (directory/"holdout.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)

if __name__=="__main__":main()
