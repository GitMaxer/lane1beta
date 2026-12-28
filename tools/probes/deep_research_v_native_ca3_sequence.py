#!/usr/bin/env python3
"""V128 observed physical sequential native CA3 writes and native next-state prediction."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,split_indices,DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.ca3_sequence_fit import masked_sequence_fit
@torch.no_grad()
def capture(owner,snapshot,digest,x):
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("native source rollback")
    h=owner.episodic;raw=[];valid=[];target=[]
    for v in x:
        tick=owner.tick_n;sub=h.tick_n
        out=owner.tick(v,ach=.7,adenosine=.1,learn=False,token_event=bool(v.norm()))
        if owner.tick_n!=tick+1 or h.tick_n!=sub+1:raise RuntimeError("native physical tick mismatch")
        a=torch.relu(h.dg_to_ca3_sparse(out.hippo.dg))*(.5+.5*.7)
        raw.append(a.clone());informative=h._has_informative_ca3_pattern(a);valid.append(bool(informative));target.append(h._binarize(a).reshape(-1).float() if informative else torch.zeros(64))
    return raw,torch.stack(target),valid
@torch.no_grad()
def run(path,ex,seed):
    import h5py
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64);owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snap=export_runtime_tree(owner);base=data_sha256(snap);rng=np.random.default_rng(seed)
    recv={m:DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic for m in ("native_order","scrambled_order")}
    inventory=[];records={"train":[],"test":[]};ticks=0
    with h5py.File(path/"shd_train.h5","r") as tr,h5py.File(path/"shd_test.h5","r") as te:
        tr_s=tr["extra/speaker"][:];te_s=te["extra/speaker"][:];train_s=set(map(int,tr_s));test_s=set(map(int,te_s))-train_s
        if not test_s:raise RuntimeError("no test speaker")
        for split,f,allowed,per in (("train",tr,train_s,4),("test",te,test_s,2)):
            ids=split_indices(f["labels"][:],f["extra/speaker"][:],allowed,per,seed+100,ex[split])
            for i in ids:
                i=int(i);stream,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
                if cropped:raise RuntimeError("cropped input")
                raw,y,v=capture(owner,snap,base,normalize_stream(stream,"channel_fast"));ticks+=len(stream)
                inventory.append(dict(split=split,index=i,label=int(f["labels"][i]),speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(stream),native_raw_sha256=data_sha256(tuple(raw)),native_y_sha256=data_sha256(y)))
                records[split].append((i,raw,y,v))
    load_runtime_tree(owner,snap,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("owner rollback")
    writes={m:0 for m in recv};train_x=[];train_y=[]
    for _,raw,y,v in records["train"]:
        for m,h in recv.items():
            h.reset_ca3_sequence();order=range(len(raw)) if m=="native_order" else rng.permutation(len(raw))
            for t in order:
                old=h.n_stored;h.ca3_store(raw[t]);writes[m]+=1
                if h.n_stored!=old+int(v[t]):raise RuntimeError("actual native sequence write receipt mismatch")
            h.reset_ca3_sequence()
        for t in range(len(raw)-1):
            if v[t] and v[t+1]:train_x.append(raw[t].reshape(-1));train_y.append(y[t+1])
    x=torch.stack(train_x);y=torch.stack(train_y)
    # Native next prediction subtracts row mean, so fit centered targets.
    yy=y-y.mean(dim=1,keepdim=True);variants={m:h.w_ca3_seq.clone() for m,h in recv.items()}
    for lam in (.1,1.,10.):variants[f"masked{lam}"]=masked_sequence_fit(x,yy,lam)
    h=recv["native_order"];old=h.w_ca3_seq.clone();before=data_sha256((h.w_ca3,h.w_ca3_assoc,h.w_ca3_seq));rows=[];calls=0
    for name,raw,y,v in records["test"]:
        for t in range(12,100,4):
            if not (v[t] and v[t+1]):continue
            expected=y[t+1]>0;cue=raw[t].reshape(-1)
            preds={"persistence":y[t]>0}
            for m,w in variants.items():
                h.w_ca3_seq.copy_(w);preds[m]=h.ca3_predict_next(cue).bool();calls+=1
            for m,p in preds.items():
                tp=int((p&expected).sum());fp=int((p&~expected).sum());fn=int((~p&expected).sum())
                rows.append(dict(seed=seed,index=name,tick=t,arm=m,exact=bool(torch.equal(p,expected)),bit=float((p==expected).float().mean()),tp=tp,fp=fp,fn=fn))
    h.w_ca3_seq.copy_(old)
    if data_sha256((h.w_ca3,h.w_ca3_assoc,h.w_ca3_seq))!=before:raise RuntimeError("trained receiver rollback")
    return dict(seed=seed,inventory=inventory,actual_source_ticks=ticks,actual_native_store_calls=writes,actual_native_stores={m:h.n_stored for m,h in recv.items()},actual_native_predictions=calls,train_pairs=len(x),weight_stats={m:dict(nonzero=int(w.count_nonzero()),diag_nonzero=int(w.diag().count_nonzero()),rms=float(w.square().mean().sqrt())) for m,w in variants.items()},rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m)
    if len(prior)<15:raise RuntimeError("incomplete prior inventory")
    runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2441,2447):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r)
        for i in r["inventory"]:ex[i["split"]].add(i["index"])
        print(seed,r["actual_source_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for arm in ("persistence","native_order","scrambled_order","masked0.1","masked1.0","masked10.0"):
        rr=[r for r in rows if r["arm"]==arm];tp=sum(r["tp"] for r in rr);fp=sum(r["fp"] for r in rr);fn=sum(r["fn"] for r in rr)
        metrics[arm]=dict(n=len(rr),exact=sum(r["exact"] for r in rr),mean_bit=sum(r["bit"] for r in rr)/len(rr),micro_f1=2*tp/max(1,2*tp+fp+fn))
    s=dict(metrics=metrics,actual_source_ticks=sum(r["actual_source_ticks"] for r in runs),actual_native_predictions=sum(r["actual_native_predictions"] for r in runs),actual_native_store_calls=sum(sum(r["actual_native_store_calls"].values()) for r in runs),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
