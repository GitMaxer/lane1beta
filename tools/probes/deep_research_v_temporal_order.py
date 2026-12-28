#!/usr/bin/env python3
"""Matched-state order memory on actual DualHippocampus EC tick trajectories.

Detached candidate/sham observes the EXACT same EC event stream as native
MergedLaplaceBank. No candidate controls native physiology or language.
"""
from __future__ import annotations
import argparse,csv,json,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.temporal_order_bank import TemporalOrderBank,fit_readout,predict_readout,select_readout

ARMS=('native','antisymmetric','symmetric_sham','bag_control')
D=32


def norm(x):return x/x.norm().clamp_min(1e-8)


@torch.no_grad()
def run_seed(seed,calibrate_readout=False):
    start=time.monotonic();g=torch.Generator().manual_seed(seed)
    role_a=norm(torch.randn(D,generator=g));role_b=torch.randn(D,generator=g);role_b=norm(role_b-role_a*torch.dot(role_a,role_b))
    owner=DualHippocampus(HippocampusCfg(n_ec=D,n_dg=96,n_ca3=64),input_dim=D,seed=seed)
    owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base_sha=data_sha256(snapshot);alphas=owner.laplace.alphas.clone()
    records=[];features={a:[] for a in ARMS};tick_count=0;paired_bags=0
    for family in range(20):
        split='train' if family<10 else 'heldout';delays=(0,8,32) if split=='train' else (0,8,32,128)
        a=norm(role_a+0.9*norm(torch.randn(D,generator=g)));b=norm(role_b+0.9*norm(torch.randn(D,generator=g)))
        gap=(1,4,12)[family%3]
        middle=[0.35*norm(torch.randn(D,generator=g)) for _ in range(gap)]
        tail=[(0.35*norm(torch.randn(D,generator=g)) if t%5==0 else torch.zeros(D)) for t in range(max(delays))]
        common_bags={d:a+b+sum(middle,torch.zeros(D))+sum(tail[:d],torch.zeros(D)) for d in delays}
        for order in (0,1):
            if load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True) is not owner or data_sha256(export_runtime_tree(owner))!=base_sha:
                raise RuntimeError('native reset failed exact owner restore')
            anti=TemporalOrderBank(D,alphas);sham=TemporalOrderBank(D,alphas,symmetric=True)
            if anti.tensor_bytes()!=owner.laplace.state.numel()*4+alphas.numel()*4 or sham.tensor_bytes()!=anti.tensor_bytes():
                raise RuntimeError('mismatched persistent state byte budget')
            first,second=(a,b) if order==0 else (b,a)
            stream=[first,*middle,second,*tail]
            for k,x in enumerate(stream):
                prev=owner.laplace.state.clone();clock=owner.tick_n;subclock=owner.episodic.tick_n
                out=owner.tick(x,ach=.5,adenosine=.1,learn=False,token_event=bool(x.norm()>0))
                if (owner.tick_n!=clock+1 or owner.episodic.tick_n!=subclock+1
                        or not torch.equal(out.laplace_state,alphas*prev+x[None,None,:])):
                    raise RuntimeError('native temporal tick/recurrence parity failure')
                tick_count+=1;anti.step(x[None,:]);sham.step(x[None,:])
                delay=k-gap-1
                if delay in delays:
                    records.append(dict(seed=seed,family=family,split=split,order=order,gap=gap,delay=delay,
                        physical_ticks=owner.tick_n,first_vector=first.clone(),bag_sha256=data_sha256(common_bags[delay])))
                    for arm,state in (('native',out.laplace_state),('antisymmetric',anti.state),('symmetric_sham',sham.state),('bag_control',common_bags[delay].repeat(8,1))):
                        features[arm].append(state.detach().clone().reshape(-1))
    if load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True) is not owner or data_sha256(export_runtime_tree(owner))!=base_sha:
        raise RuntimeError('final native owner rollback failed')
    # Pair same input multiset, gap and delay. Bag control MUST be identical
    # across switched order; no external order label in the stream encoding.
    pairs={}
    for i,r in enumerate(records):pairs.setdefault((r['family'],r['delay']),{})[r['order']]=i
    for pair in pairs.values():
        a,b=pair[0],pair[1]
        if records[a]['bag_sha256']!=records[b]['bag_sha256'] or not torch.equal(features['bag_control'][a],features['bag_control'][b]):
            raise RuntimeError('paired order perturbation did not preserve bag')
        paired_bags+=1
    train=[i for i,r in enumerate(records) if r['split']=='train'];test=[i for i,r in enumerate(records) if r['split']=='heldout']
    if {records[i]['family'] for i in train}&{records[i]['family'] for i in test}:raise RuntimeError('family leakage')
    y=torch.tensor([[1. if r['order']==0 else -1.] for r in records]);first=torch.stack([r['first_vector'] for r in records]);rows=[];summaries={}
    calibrations={}
    for arm in ARMS:
        x=torch.stack(features[arm])
        if calibrate_readout:
            fs=[records[i]['family'] for i in train]
            fit,c1=select_readout(x[train],y[train],fs,classification=True)
            memory,c2=select_readout(x[train],first[train],fs)
            calibrations[arm]=dict(order=c1,recall=c2)
        else:fit=fit_readout(x[train],y[train]);memory=fit_readout(x[train],first[train])
        score=predict_readout(fit,x[test]).flatten();pred=predict_readout(memory,x[test]);cos=torch.nn.functional.cosine_similarity(pred,first[test],dim=1);mse=(pred-first[test]).square().mean(1)
        arm_rows=[]
        for j,i in enumerate(test):
            r=records[i];inferred=0 if float(score[j])>=0 else 1
            row={k:v for k,v in r.items() if k!='first_vector'}|dict(arm=arm,predicted_order=inferred,correct=inferred==r['order'],order_score=float(score[j]),
                      first_event_cosine=float(cos[j]),first_event_mse=float(mse[j]),state_sha256=data_sha256(x[i]),first_event_sha256=data_sha256(first[i]))
            rows.append(row);arm_rows.append(row)
        groups={}
        for delay in (0,8,32,128):
            rr=[r for r in arm_rows if r['delay']==delay];by={}
            for r in rr:by.setdefault(r['family'],[]).append(r['correct'])
            groups[str(delay)]=dict(count=len(rr),correct=sum(r['correct'] for r in rr),both_orders=sum(len(v)==2 and all(v) for v in by.values()),
                                    mean_first_cosine=sum(r['first_event_cosine'] for r in rr)/len(rr),mean_mse=sum(r['first_event_mse'] for r in rr)/len(rr))
        summaries[arm]=groups
    return dict(seed=seed,physical_native_ticks=tick_count,paired_bags=paired_bags,training_rows=len(train),heldout_rows=len(test),
                persistent_dynamic_bytes=8*D*4,native_and_candidate_decay_bytes=8*4,arms=summaries,rows=rows,
                exact_owner_rollback=True,calibrations=calibrations,elapsed_seconds=round(time.monotonic()-start,3),release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[211,223,227,229,233]);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--calibrate-readout',action='store_true');a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error('unique seeds required')
    torch.set_num_threads(1);a.output_dir.mkdir(parents=True,exist_ok=True);results=[];rows=[]
    for seed in a.seeds:
        r=run_seed(seed,a.calibrate_readout);rows.extend(r.pop('rows'));results.append(r);print(seed,r['physical_native_ticks'],{k:v['128']['correct'] for k,v in r['arms'].items()},flush=True)
        (a.output_dir/'summary.json').write_text(json.dumps(dict(schema='ziwago.research.temporal_order.v1',seeds=a.seeds,results=results,release_permitted=False),indent=2,allow_nan=False)+'\n')
        with (a.output_dir/'holdout.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    return 0
if __name__=='__main__':raise SystemExit(main())
