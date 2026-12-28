#!/usr/bin/env python3
"""V48 actual public event-data native cross-modal identity disambiguation."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,split_indices,event_bins,BINS,DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from tools.probes.deep_research_v_shd_temporal_robustness import previous_inventory
from ziwago.research.vector_dht_scan import retrieve
from ziwago.research.dht_read_window import compile_window,current
KINDS=("baseline","onset_shift","channel_jitter")
ARMS=("ca3_only","native_lsh","full_multimodal","exact_ca3_group_full")

def unique_margin(ids,scores,threshold=.025):
    # Score margin is a fixed exploratory threshold, not calibrated
    # confidence; no statistical or live permission.
    if not ids:return None
    if len(ids)>1 and scores[0]-scores[1]<threshold:return None
    return ids[0]

@torch.no_grad()
def capture(owner,snapshot,digest,stream,kind,chosen,g):
    h=owner.episodic
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("native restore mismatch")
    zero=torch.zeros(12,DIM)
    if kind=="baseline":x=torch.cat((stream,zero));at=chosen
    elif kind=="onset_shift":x=torch.cat((zero,stream));at=chosen+12
    elif kind=="channel_jitter":
        scale=1.+.1*torch.where(torch.rand(DIM,generator=g)>.5,1.,-1.)
        x=torch.cat((stream*scale,zero));at=chosen
    else:raise ValueError("invalid view")
    receipt=None;chosen_actual=None
    for k,v in enumerate(x):
        tick=owner.tick_n;sub=h.tick_n
        out=owner.tick(v,ach=.7,adenosine=.1,learn=False,token_event=bool(v.norm()))
        if owner.tick_n!=tick+1 or h.tick_n!=sub+1:raise RuntimeError("native clock mismatch")
        if receipt is None and (chosen is None and k>=30 and bool(v.count_nonzero()) or chosen is not None and k==at):
            raw=torch.relu(h.dg_to_ca3_sparse(out.hippo.dg))*(.5+.5*.7)
            if h._has_informative_ca3_pattern(raw):
                receipt=(out.hippo.ec.clone(),out.hippo.dg.clone(),raw.clone(),h._context_ema.clone());chosen_actual=k
    return receipt,chosen_actual,len(x)

@torch.no_grad()
def run(path,ex,seed,split_seed):
    import h5py
    g=torch.Generator().manual_seed(seed+7);cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64)
    owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
    receiver=DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic;d=receiver.vsa_dht
    rows=[];inventory=[];items=[];codes={};ticks=0;events=0
    with h5py.File(path/"shd_train.h5","r") as f:
        labels=f["labels"][:];speakers=f["extra/speaker"][:]
        ids=split_indices(labels,speakers,set(map(int,speakers)),7,split_seed,ex)
        ids=np.random.default_rng(split_seed+1).permutation(ids)
        for idx in ids:
            idx=int(idx);stream,total,cropped=event_bins(f["spikes/times"][idx],f["spikes/units"][idx])
            if cropped:
                inventory.append(dict(index=idx,split="train",speaker=int(speakers[idx]),label=int(labels[idx]),events=total,cropped=cropped,role="duration_exclusion"))
                continue
            first,k,t=capture(owner,snapshot,base,stream,"baseline",None,g);ticks+=t;events+=total
            r=dict(index=idx,split="train",speaker=int(speakers[idx]),label=int(labels[idx]),events=total,chosen_bin=k,input_sha256=data_sha256(stream))
            if first is None:
                r["role"]="no_eligible_event";inventory.append(r);continue
            views=dict(baseline=first);valid=True
            for kind in KINDS[1:]:
                v,view_k,t=capture(owner,snapshot,base,stream,kind,k,g);ticks+=t;events+=total
                if v is None:valid=False
                views[kind]=v
            if not valid:
                r["role"]="perturbation_refused";inventory.append(r);continue
            ep=None
            if len(items)<80:
                ec,dg,ca3,ctx=first;ep=d.next_ep_id
                if not receiver.store_episode(ec,dg,ca3,error=.5,uncertainty=.3,context=ctx):raise RuntimeError("actual native DHT store refused")
                codes[ep]=receiver._binarize(ca3)
            r["role"]="stored" if ep is not None else "unstored";r["native_dht_episode_id"]=ep
            r["receipt_sha256"]={kind:data_sha256(v) for kind,v in views.items()}
            inventory.append(r);items.append((idx,ep,views))
            if len(items)==100:break
    if len(items)!=100 or len(d.episodes_vsa)!=80:raise RuntimeError("insufficient observed native episode population")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("source rollback mismatch")
    snap,receipt=compile_window(d);ids=sorted(codes);matrix=torch.stack([codes[i] for i in ids])
    for idx,target,views in items:
        for kind,(ec,dg,ca3,ctx) in views.items():
            code=receiver._binarize(ca3);similarity=(matrix==code).float().mean(-1)
            ca3_rank=sorted(ids,key=lambda i:(-float(similarity[i]),i));ca3_scores=[float(similarity[i]) for i in ca3_rank]
            group={i for i in ids if torch.equal(codes[i],code)}
            q=receiver.modality_codes(ec,dg,ca3,context=ctx)
            native=d.retrieve_multiprobe(q,ca1_mismatch=.3,top_k=80);full=retrieve(snap,q,top_k=80)
            group_rank=[(i,s) for i,s in zip(full["top_episode_ids"],full["top_scores"]) if i in group]
            variants=dict(ca3_only=(ca3_rank,ca3_scores),native_lsh=(native["top_episode_ids"],native["top_scores"]),
                full_multimodal=(full["top_episode_ids"],full["top_scores"]),exact_ca3_group_full=([i for i,_ in group_rank],[s for _,s in group_rank]))
            for arm,(rank,scores) in variants.items():
                selected=unique_margin(rank,scores)
                rows.append(dict(seed=seed,index=idx,target=target,kind=kind,arm=arm,top5=rank[:5],scores=scores[:5],group_size=len(group),target_in_exact_group=target in group,
                                 selected=selected,correct_top1=target is not None and bool(rank) and rank[0]==target,correct_top5=target is not None and target in rank[:5],
                                 accepted_correct=target is not None and selected==target,accepted_wrong=selected is not None and selected!=target))
    if not current(d,receipt):raise RuntimeError("native current receipt changed")
    return dict(seed=seed,split_seed=split_seed,inventory=inventory,actual_source_ticks=ticks,actual_event_presentations=events,actual_dht_stored=len(codes),
                unique_ca3_codes=len(torch.unique(matrix,dim=0)),duplicate_residents=sum(int((matrix==v).all(-1).sum())>1 for v in matrix),rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--prior",type=Path,action="append",required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex=previous_inventory(a.prior,m)["train"];runs=[];rows=[]
    for seed,ss in ((1117,20270105),(1123,20270106)):
        r=run(a.assets,ex,seed,ss);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for kind in KINDS:
        for arm in ARMS:
            v=[r for r in rows if (r["kind"],r["arm"])==(kind,arm)];stored=[r for r in v if r["target"] is not None];novel=[r for r in v if r["target"] is None]
            metrics[f"{kind}:{arm}"]=dict(stored_n=len(stored),novel_n=len(novel),top1=sum(r["correct_top1"] for r in stored),top5=sum(r["correct_top5"] for r in stored),
                accepted_correct=sum(r["accepted_correct"] for r in stored),accepted_wrong=sum(r["accepted_wrong"] for r in stored),novel_false_accept=sum(r["accepted_wrong"] for r in novel),target_in_exact_group=sum(r["target_in_exact_group"] for r in stored))
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,runs=[{k:v for k,v in r.items() if k!="inventory"} for r in runs]),indent=2,allow_nan=False)+"\n");print(metrics)
if __name__=="__main__":main()
