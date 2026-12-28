#!/usr/bin/env python3
"""V79 frozen soft-address guard transferred to official actual visual N-MNIST events."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from tools.probes.deep_research_v_nmnist_transfer import manifest
from ziwago.research.nmnist_events import event_bins,decode_events
from tools.probes.deep_research_v_shd_multimodal_identity import capture,unique_margin
from ziwago.research.vector_dht_scan import retrieve
from ziwago.research.soft_dht_scan import retrieve as retrieve_soft
from ziwago.research.dht_read_window import compile_window,current
from ziwago.research.causal_gain import normalize_stream
ARMS=("raw","channel_fast")
KINDS=("base","late_switch","fluctuating_gain","channel_dropout")

@torch.no_grad()
def run(path,ex,seed,split_seed,excluded_hashes,*,stored_n=40,novel_n=20,gain_amplitude=.1,drop_count=2):
    if type(stored_n) is not int or type(novel_n) is not int or not 1<=stored_n<=80 or not 1<=novel_n<=80:raise ValueError("invalid bounded identity panel")
    if not 0<gain_amplitude<=.5 or type(drop_count) is not int or not 1<=drop_count<=8:raise ValueError("invalid bounded perturbation")
    total_n=stored_n+novel_n
    g=torch.Generator().manual_seed(seed+7);cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64)
    owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
    receivers={arm:DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic for arm in ARMS}
    rows=[];inventory=[];items=[];ticks=events=0
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        ids=np.random.default_rng(split_seed).permutation(ids)
        for idx in ids:
            idx=str(idx);raw=f.read(idx);stream,rec=event_bins(raw);total=rec["events"];cropped=rec["cropped"]
            r=dict(index=idx,split="Train",label=int(idx.split("/")[1]),events=total,recording_sha256=hashlib.sha256(raw).hexdigest(),input_sha256=data_sha256(stream))
            if r["recording_sha256"] in excluded_hashes:r["role"]="duplicate_recording_exclusion";inventory.append(r);continue
            excluded_hashes.add(r["recording_sha256"])
            if cropped:r.update(role="duration_exclusion",cropped=cropped);inventory.append(r);continue
            first,k,t=capture(owner,snapshot,base,stream,"baseline",None,g);ticks+=t;events+=total
            if first is None:r["role"]="no_eligible_event";inventory.append(r);continue
            gain=1.+gain_amplitude*torch.where(torch.rand(DIM,generator=g)>.5,1.,-1.)
            switch_at=max(0,k-1)
            switch=torch.cat((stream[:switch_at]*gain,stream[switch_at:]*(2-gain)))
            fluct=1.+gain_amplitude*torch.where(torch.rand(stream.shape,generator=g)>.5,1.,-1.)
            drop=torch.randperm(DIM,generator=g)[:drop_count]
            dropped=stream.clone();dropped[:,drop]=0.
            x,y,p,t,_=decode_events(raw);channels=((y*4//34)*4+x*4//34)*2+p
            removed=int(np.isin(channels,drop.numpy()).sum())
            r["dropped_channels"]=drop.tolist();r["removed_source_events"]=removed;r["switch_at"]=switch_at
            streams=dict(base=stream,late_switch=switch,fluctuating_gain=stream*fluct,channel_dropout=dropped)
            views={arm:{} for arm in ARMS};norm_hash={};event_hash={}
            for arm in ARMS:
                norm_hash[arm]={};event_hash[arm]={}
                for kind,x in streams.items():
                    inp=normalize_stream(x,arm);norm_hash[arm][kind]=data_sha256(inp);event_hash[arm][kind]=data_sha256(inp[k])
                    if arm=="raw" and kind=="base":obs=first
                    else:
                        obs,_,t=capture(owner,snapshot,base,inp,"baseline",k,g);ticks+=t;events+=total-(removed if kind=="channel_dropout" else 0)
                    views[arm][kind]=obs
            r["chosen_bin"]=k;r["normalized_input_sha256"]=norm_hash;r["event_input_sha256"]=event_hash
            if any(views[a]["base"] is None for a in ARMS):
                r["role"]="matched_baseline_refusal";inventory.append(r);continue
            target=None
            if len(items)<stored_n:
                target=len(items)
                for arm,h in receivers.items():
                    ec,dg,ca3,ctx=views[arm]["base"]
                    if h.vsa_dht.next_ep_id!=target or not h.store_episode(ec,dg,ca3,error=.5,uncertainty=.3,context=ctx):raise RuntimeError("native storage mismatch")
            r["role"]="stored" if target is not None else "unstored";r["native_episode_id"]=target
            inventory.append(r);items.append((idx,target,views,norm_hash,event_hash))
            if len(items)==total_n:break
    if len(items)!=total_n:raise RuntimeError("insufficient matched accepted source samples")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("source rollback mismatch")
    unique={}
    for arm,h in receivers.items():
        d=h.vsa_dht;snap,receipt=compile_window(d)
        unique[arm]=len(torch.unique(torch.stack([h._binarize(v[arm]["base"][2]) for _,target,v,_,_ in items if target is not None]),dim=0))
        for idx,target,views,hashes,event_hashes in items:
            for kind,view in views[arm].items():
                if view is None:
                    rows.append(dict(seed=seed,index=idx,target=target,arm=arm,kind=kind,top5=[],scores=[],selected=None,selective=None,soft4_top5=[],soft4_selected=None,soft_selective=None,refused=True,event_equal_base=event_hashes[arm][kind]==event_hashes[arm]["base"],input_equal_base=hashes[arm][kind]==hashes[arm]["base"]))
                    continue
                ec,dg,ca3,ctx=view;q=h.modality_codes(ec,dg,ca3,context=ctx)
                result=retrieve(snap,q,top_k=5)
                rank=result["top_episode_ids"];scores=result["top_scores"];selected=unique_margin(rank,scores)
                native=d.retrieve_multiprobe(q,ca1_mismatch=.3,top_k=5)
                selective=None
                if rank and scores[0]>=.7 and scores[0]-(scores[1] if len(scores)>1 else 0.)>=.2 and native["top_episode_ids"][:1]==rank[:1]:selective=rank[0]
                soft2=retrieve_soft(snap,q,radius=2,top_k=5);soft4=retrieve_soft(snap,q,radius=4,top_k=5)
                sr=soft4["top_episode_ids"];ss=soft4["top_scores"];soft_selected=unique_margin(sr,ss)
                soft_selective=None
                # FROZEN V54 policy from synthetic owners; no recalibration.
                if sr and ss[0]>=.3 and ss[0]-(ss[1] if len(ss)>1 else 0.)>=.1 and soft2["top_episode_ids"][:1]==sr[:1]:soft_selective=sr[0]
                rows.append(dict(seed=seed,index=idx,target=target,arm=arm,kind=kind,top5=rank,scores=scores,selected=selected,selective=selective,soft4_top5=sr,soft4_scores=ss,soft4_selected=soft_selected,soft_selective=soft_selective,native_top5=native["top_episode_ids"],soft2_top5=soft2["top_episode_ids"],soft2_scores=soft2["top_scores"],refused=False,event_equal_base=event_hashes[arm][kind]==event_hashes[arm]["base"],input_equal_base=hashes[arm][kind]==hashes[arm]["base"]))
        if not current(d,receipt):raise RuntimeError("native receiver changed")
    return dict(seed=seed,split_seed=split_seed,inventory=inventory,actual_source_ticks=ticks,actual_event_presentations=events,actual_dht_stored=stored_n*len(ARMS),unique_ca3_codes=unique,rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--prior",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);prior=json.loads(a.prior.read_text())
    if prior["asset_hashes"]!=m:raise ValueError("visual archive mismatch")
    ex={r["name"] for r in prior["inventory"]+prior["exclusions"] if r["split"]=="Train"};excluded_hashes={r["sha256"] for r in prior["inventory"]+prior["exclusions"]};runs=[];rows=[]
    for seed,ss in ((1709,20270123),(1721,20270124)):
        r=run(a.assets,ex,seed,ss,excluded_hashes);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for kind in KINDS:
        for arm in ARMS:
            v=[r for r in rows if (r["kind"],r["arm"])==(kind,arm)];stored=[r for r in v if r["target"] is not None];novel=[r for r in v if r["target"] is None]
            metrics[f"{kind}:{arm}"]=dict(stored_n=len(stored),novel_n=len(novel),top1=sum(bool(r["top5"]) and r["top5"][0]==r["target"] for r in stored),top5=sum(r["target"] in r["top5"] for r in stored),
                accepted_correct=sum(r["selected"]==r["target"] for r in stored),accepted_wrong=sum(r["selected"] is not None and r["selected"]!=r["target"] for r in stored),novel_false_accept=sum(r["selected"] is not None for r in novel),refused=sum(r["refused"] for r in v),input_equal_base=sum(r["input_equal_base"] for r in v),event_equal_base=sum(r["event_equal_base"] for r in v),selective_correct=sum(r["selective"]==r["target"] for r in stored),selective_wrong=sum(r["selective"] is not None and r["selective"]!=r["target"] for r in stored),selective_novel_false=sum(r["selective"] is not None for r in novel),soft4_top1=sum(bool(r["soft4_top5"]) and r["soft4_top5"][0]==r["target"] for r in stored),soft4_top5=sum(r["target"] in r["soft4_top5"] for r in stored),soft4_correct=sum(r["soft4_selected"]==r["target"] for r in stored),soft4_wrong=sum(r["soft4_selected"] is not None and r["soft4_selected"]!=r["target"] for r in stored),soft4_novel_false=sum(r["soft4_selected"] is not None for r in novel),soft_selective_correct=sum(r["soft_selective"]==r["target"] for r in stored),soft_selective_wrong=sum(r["soft_selective"] is not None and r["soft_selective"]!=r["target"] for r in stored),soft_selective_novel_false=sum(r["soft_selective"] is not None for r in novel))
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,runs=[{k:v for k,v in r.items() if k!="inventory"} for r in runs]),indent=2,allow_nan=False)+"\n");print(metrics)
if __name__=="__main__":main()
