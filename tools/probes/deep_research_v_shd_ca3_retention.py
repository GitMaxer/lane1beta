#!/usr/bin/env python3
"""V47 real public SHD observed native CA3 retention/false-recognition."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,split_indices,event_bins,BINS,DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from tools.probes.deep_research_v_shd_temporal_robustness import previous_inventory
from ziwago.research.storkey_ca3 import storkey_update
ARMS=("native_decay","hebb_no_decay","storkey_decay","storkey_slow_decay","storkey_no_decay")
CHECKPOINTS=(8,32,64,128)

@torch.no_grad()
def capture(path,excluded,seed,split_seed):
    import h5py
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64)
    owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);h=owner.episodic
    owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
    inventory=[];patterns=[];ticks=0;events=0
    with h5py.File(path/"shd_train.h5","r") as f:
        labels=f["labels"][:];speakers=f["extra/speaker"][:]
        ids=split_indices(labels,speakers,set(map(int,speakers)),10,split_seed,excluded)
        rng=np.random.default_rng(split_seed+1);ids=rng.permutation(ids)
        for idx in ids:
            idx=int(idx);stream,total,cropped=event_bins(f["spikes/times"][idx],f["spikes/units"][idx])
            if cropped:raise RuntimeError("cropped event stream")
            load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
            if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("owner restore mismatch")
            raw=None;chosen=None
            for k,x in enumerate(stream):
                before=owner.tick_n;sub=h.tick_n
                out=owner.tick(x,ach=.7,adenosine=.1,learn=False,token_event=bool(x.norm()))
                if owner.tick_n!=before+1 or h.tick_n!=sub+1:raise RuntimeError("native clock mismatch")
                if raw is None and k>=30 and bool(x.count_nonzero()):
                    candidate=torch.relu(h.dg_to_ca3_sparse(out.hippo.dg))*(.5+.5*.7)
                    if h._has_informative_ca3_pattern(candidate):raw=candidate.clone();chosen=k
                ticks+=1
            r=dict(index=idx,split="train",speaker=int(speakers[idx]),label=int(labels[idx]),events=total,chosen_bin=chosen,
                   input_sha256=data_sha256(stream),raw_sha256=data_sha256(raw) if raw is not None else None)
            events+=total
            if raw is not None:
                r["role"]="store" if len(patterns)<128 else "unstored";patterns.append(raw)
            else:r["role"]="no_eligible_event"
            inventory.append(r)
            if len(patterns)==160:break
    if len(patterns)!=160:raise RuntimeError("insufficient observed CA3 samples")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("native final rollback mismatch")
    return cfg,patterns,inventory,ticks,events

@torch.no_grad()
def assess(seed,cfg,patterns):
    g=torch.Generator().manual_seed(seed+1)
    owners={a:DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic for a in ARMS}
    truth=torch.stack([owners[ARMS[0]]._binarize(p) for p in patterns]);novel=truth[128:]
    rows=[]
    for i,raw in enumerate(patterns[:128]):
        xi=truth[i]
        for arm,h in owners.items():
            w=h.w_ca3.clone();count=h.n_stored;h.reset_ca3_sequence();h.ca3_store(raw)
            if h.n_stored!=count+1 or h.w_ca3_seq.count_nonzero() or h.w_ca3_assoc.count_nonzero():raise RuntimeError("native CA3 store mismatch")
            decay=1.
            if count>=h.capacity:
                if arm in ("native_decay","storkey_decay"):decay=h.capacity/(h.capacity+1.)
                elif arm=="storkey_slow_decay":decay=(4*h.capacity)/(4*h.capacity+1.)
            candidate=storkey_update(w,xi,decay=decay,strength=0. if arm.startswith("hebb") or arm=="native_decay" else 1.)
            if arm!="native_decay":h.w_ca3.copy_(candidate)
            elif not torch.equal(h.w_ca3,candidate):raise RuntimeError("matched native reconstruction mismatch")
        if i+1 not in CHECKPOINTS:continue
        targets=truth[:i+1];old=targets>0;unique=len(torch.unique(targets,dim=0))
        novel_mask=~(novel[:,None,:]==targets[None,:,:]).all(-1).any(-1)
        for noise in (0,8,16):
            cues=torch.cat((targets,novel)).clone()
            for cue in cues:
                if noise:cue[torch.randperm(64,generator=g)[:noise]]*=-1
            for arm,h in owners.items():
                h._ach=.7;h.adenosine=.1;pred=h.ca3_retrieve(cues).bool()
                if h.w_ca3_seq.count_nonzero() or h.w_ca3_assoc.count_nonzero():raise RuntimeError("isolation lost")
                for k in range(len(targets)):
                    bits=pred[k]==old[k]
                    rows.append(dict(seed=seed,arm=arm,checkpoint=i+1,source_index=k,age=i-k,noise_bits=noise,role="stored",exact=bool(bits.all()),bit_accuracy=float(bits.float().mean()),unique_patterns=unique,weight_rms=float(h.w_ca3.square().mean().sqrt()),clipped_edges=int((h.w_ca3.abs()==1).sum())))
                novel_pred=pred[len(targets):]
                match=(novel_pred[:,None,:]==old[None,:,:]).all(-1).any(-1)
                for k in range(len(novel)):
                    rows.append(dict(seed=seed,arm=arm,checkpoint=i+1,source_index=128+k,noise_bits=noise,role="unstored",distinct=bool(novel_mask[k]),false_exact_memory=bool(novel_mask[k] and match[k]),exact_novel=bool((novel_pred[k]==(novel[k]>0)).all())))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--prior",type=Path,action="append",required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex=previous_inventory(a.prior,m)["train"];runs=[];rows=[]
    for seed,ss in ((1103,20270103),(1109,20270104)):
        cfg,patterns,inventory,ticks,events=capture(a.assets,ex,seed,ss)
        assert not {x["index"] for x in inventory}&ex
        ex.update(x["index"] for x in inventory)
        rows.extend(assess(seed,cfg,patterns));runs.append(dict(seed=seed,split_seed=ss,inventory=inventory,actual_source_ticks=ticks,actual_input_events=events,observed_patterns=160,native_writer_calls=128*len(ARMS),candidate_writes=128*(len(ARMS)-1),native_batched_retrieval_calls=len(CHECKPOINTS)*3*len(ARMS)))
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for ck in CHECKPOINTS:
        for noise in (0,8,16):
            for arm in ARMS:
                v=[r for r in rows if (r["checkpoint"],r["noise_bits"],r["arm"])==(ck,noise,arm)]
                stored=[r for r in v if r["role"]=="stored"];novel=[r for r in v if r["role"]=="unstored" and r["distinct"]]
                metrics[f"{ck}:{noise}:{arm}"]=dict(n=len(stored),exact=sum(r["exact"] for r in stored),mean_bit_accuracy=sum(r["bit_accuracy"] for r in stored)/len(stored),old_exact=sum(r["exact"] for r in stored if r["age"]>=ck//2),recent_exact=sum(r["exact"] for r in stored if r["age"]<ck//2),novel_distinct_n=len(novel),false_exact_memory=sum(r["false_exact_memory"] for r in novel),exact_novel=sum(r["exact_novel"] for r in novel),unique_per_seed={s:next(r["unique_patterns"] for r in stored if r["seed"]==s) for s in (1103,1109)})
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_source_ticks","actual_input_events","observed_patterns","native_writer_calls","candidate_writes","native_batched_retrieval_calls")}),indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in metrics.items() if k.startswith("128:8:")})
if __name__=="__main__":main()
