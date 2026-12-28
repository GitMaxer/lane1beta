#!/usr/bin/env python3
"""V125 actual native SHD speaker-disjoint future CA3 prediction via fixed causal delayed motifs."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,split_indices,DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.causal_delay_motif import lag_features,ridge_fit
MODES=("current","bag","shuffle","delay")
HORIZONS=(1,5,10)
@torch.no_grad()
def capture(owner,snapshot,digest,x):
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("native source rollback")
    h=owner.episodic;xs=[];ys=[];valid=[]
    for t,v in enumerate(x):
        tick=owner.tick_n;sub=h.tick_n
        out=owner.tick(v,ach=.7,adenosine=.1,learn=False,token_event=bool(v.norm()))
        if owner.tick_n!=tick+1 or h.tick_n!=sub+1:raise RuntimeError("native physical tick mismatch")
        raw=torch.relu(h.dg_to_ca3_sparse(out.hippo.dg))*(.5+.5*.7)
        xs.append(torch.nn.functional.normalize(torch.cat((out.hippo.ec.flatten(),out.hippo.dg.flatten(),raw.flatten())),dim=0))
        informative=h._has_informative_ca3_pattern(raw);valid.append(bool(informative));ys.append(h._binarize(raw).reshape(-1).float() if informative else torch.zeros(64))
    return torch.stack(xs),torch.stack(ys),valid
def prior_exclusions(root,m):
    ex={s:set() for s in ("train","test")};prior=[]
    for p in sorted(root.glob("*/*.json")):
        if p.name not in ("raw.json","inventory.json"):continue
        z=json.loads(p.read_text());a=z.get("asset_hashes") if isinstance(z,dict) else None
        if a==m:
            from ziwago.research.source_inventory import matched_inventory_rows
            rows=[(r["split"],r) for r in matched_inventory_rows(z,root,m)]
        elif isinstance(a,dict) and a.get("sound")==m:rows=[("train",r) for r in z["inventory"] if r["modality"]=="sound"]
        elif isinstance(a,dict) and a.get("shd")==m:rows=[(r["source"].removeprefix("shd_"),r) for r in z["rows"] if r["source"].startswith("shd_")]
        else:continue
        for split,r in rows:ex[split].add(int(r["index"]))
        prior.append(str(p))
    return ex,prior
@torch.no_grad()
def run(path,ex,seed):
    import h5py
    owner=DualHippocampus(HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64),input_dim=DIM,seed=seed);owner.laplace.reset_state();snap=export_runtime_tree(owner);base=data_sha256(snap);rng=np.random.default_rng(seed)
    records={"train":[],"test":[]};inventory=[];ticks=0
    with h5py.File(path/"shd_train.h5","r") as tr,h5py.File(path/"shd_test.h5","r") as te:
        tr_s=tr["extra/speaker"][:];te_s=te["extra/speaker"][:];train_s=set(map(int,tr_s));test_s=set(map(int,te_s))-train_s
        if not test_s:raise RuntimeError("no fresh official test speaker")
        for split,f,allowed,per in (("train",tr,train_s,4),("test",te,test_s,2)):
            ids=split_indices(f["labels"][:],f["extra/speaker"][:],allowed,per,seed+100,ex[split])
            for i in ids:
                i=int(i);stream,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
                if cropped:raise RuntimeError("cropped input")
                x,y,v=capture(owner,snap,base,normalize_stream(stream,"channel_fast"));ticks+=len(stream)
                inventory.append(dict(split=split,index=i,label=int(f["labels"][i]),speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(stream),native_x_sha256=data_sha256(x),native_y_sha256=data_sha256(y)))
                records[split].append((i,x,y,v))
    load_runtime_tree(owner,snap,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("owner rollback")
    rows=[];receipts={}
    for horizon in HORIZONS:
        feats={s:{m:[] for m in MODES} for s in records};targets={s:[] for s in records};pers={s:[] for s in records};ids={s:[] for s in records}
        for split,rr in records.items():
            for i,x,y,v in rr:
                for t in range(12,100,4):
                    # Only use informative observed target to evaluate pattern
                    # prediction; selection depends on target validity, not label.
                    if not (v[t] and v[t+horizon]):continue
                    p=rng.permutation(4).tolist()
                    for mode in MODES:feats[split][mode].append(lag_features(x,t,mode=mode,permutation=p))
                    targets[split].append(y[t+horizon]);pers[split].append(y[t]>0);ids[split].append((i,t))
        y=torch.stack(targets["train"]);truth=torch.stack(targets["test"])>0;receipts[horizon]=dict(train_rows=len(y),test_rows=len(truth),feature_width=feats["train"]["delay"][0].numel(),target_width=64)
        preds={"persistence":torch.stack(pers["test"])}
        for m in MODES:
            w=ridge_fit(torch.stack(feats["train"][m]),y,.1);preds[m]=(torch.stack(feats["test"][m])@w)>0
        for m,p in preds.items():
            for (i,t),a,b in zip(ids["test"],p,truth,strict=True):
                tp=int((a&b).sum());fp=int((a&~b).sum());fn=int((~a&b).sum())
                rows.append(dict(seed=seed,index=i,tick=t,horizon=horizon,arm=m,exact=bool(torch.equal(a,b)),bit=float((a==b).float().mean()),tp=tp,fp=fp,fn=fn))
    return dict(seed=seed,inventory=inventory,actual_source_ticks=ticks,receipts=receipts,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m)
    if len(prior)<15:raise RuntimeError("incomplete prior inventory")
    runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2389,2393):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r)
        for i in r["inventory"]:ex[i["split"]].add(i["index"])
        print(seed,r["actual_source_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for h in HORIZONS:
        for arm in ("persistence",)+MODES:
            rr=[r for r in rows if r["horizon"]==h and r["arm"]==arm];tp=sum(r["tp"] for r in rr);fp=sum(r["fp"] for r in rr);fn=sum(r["fn"] for r in rr)
            metrics[f"{h}:{arm}"]=dict(n=len(rr),exact=sum(r["exact"] for r in rr),mean_bit=sum(r["bit"] for r in rr)/len(rr),micro_f1=2*tp/max(1,2*tp+fp+fn))
    s=dict(metrics=metrics,actual_source_ticks=sum(r["actual_source_ticks"] for r in runs),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
