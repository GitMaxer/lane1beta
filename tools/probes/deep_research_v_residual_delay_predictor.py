#!/usr/bin/env python3
"""V127 grouped training calibration of residual future native CA3 prediction on official N-MNIST."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_causal_delay_motif import capture,DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from ziwago.research.nmnist_events import event_bins
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.residual_delay_predictor import features,fit_select,predict
MODES=("current","bag","delay","innovation");HORIZONS=(1,5,10)
def prior_exclusions(root,m):
    ex=set();hashes=set();prior=[]
    for p in sorted(root.glob("*/*.json")):
        if p.name not in ("raw.json","inventory.json"):continue
        z=json.loads(p.read_text());a=z.get("asset_hashes") if isinstance(z,dict) else None
        if a==m:
            from ziwago.research.source_inventory import matched_inventory_rows
            rr=matched_inventory_rows(z,root,m)+z.get("exclusions",[])
        elif isinstance(a,dict) and a.get("vision")==m:rr=[r for r in z["inventory"] if r["modality"]=="vision"]
        elif isinstance(a,dict) and a.get("nmnist")==m:rr=[r for r in z["rows"] if r["source"].startswith("nmnist_")]
        else:continue
        for r in rr:ex.add(r.get("name",r.get("index")));hashes.add(r.get("sha256",r.get("recording_sha256")))
        prior.append(str(p))
    return ex,hashes,prior
@torch.no_grad()
def run(path,ex,hashes,seed):
    owner=DualHippocampus(HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64),input_dim=DIM,seed=seed);owner.laplace.reset_state();snap=export_runtime_tree(owner);base=data_sha256(snap);rng=np.random.default_rng(seed)
    recordings={"Train":[],"Test":[]};inventory=[];ticks=0
    for split,quota in (("Train",8),("Test",4)):
        with zipfile.ZipFile(path/(split+".zip")) as f:
            names=[n for n in f.namelist() if n.endswith(".bin") and n not in ex]
            for label in range(10):
                selected=0
                for name in rng.permutation(sorted(n for n in names if int(n.split("/")[1])==label)):
                    name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();stream,rc=event_bins(raw)
                    if h in hashes or rc["cropped"]:continue
                    hashes.add(h);x,y,v=capture(owner,snap,base,normalize_stream(stream,"channel_fast"));ticks+=len(stream)
                    fold=selected%3;inventory.append(dict(index=name,split=split,label=label,sha256=h,events=rc["events"],fold=fold,native_x_sha256=data_sha256(x),native_y_sha256=data_sha256(y)))
                    recordings[split].append((name,fold,x,y,v));selected+=1
                    if selected==quota:break
                if selected!=quota:raise RuntimeError("insufficient balanced inventory")
    load_runtime_tree(owner,snap,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("owner rollback")
    rows=[];receipts={}
    for h in HORIZONS:
        fs={s:{m:[] for m in MODES} for s in recordings};ys={s:[] for s in recordings};ps={s:[] for s in recordings};ids={s:[] for s in recordings};folds=[]
        for split,rec in recordings.items():
            for name,fold,x,y,v in rec:
                for t in range(12,61,4):
                    if not (v[t] and v[t+h]):continue
                    for mode in MODES:fs[split][mode].append(features(x,t,mode))
                    ys[split].append(y[t+h]);ps[split].append(y[t]);ids[split].append((name,t))
                    if split=="Train":folds.append(fold)
        y=torch.stack(ys["Train"]);prior=torch.stack(ps["Train"]);truth=torch.stack(ys["Test"])>0;test_prior=torch.stack(ps["Test"]);folds=torch.tensor(folds)
        receipts[h]={"train_rows":len(y),"test_rows":len(truth),"calibration":{}}
        pred={"persistence":test_prior>0}
        for mode in MODES:
            x=torch.stack(fs["Train"][mode]);v=torch.stack(fs["Test"][mode])
            for residual in (False,True):
                arm=f"{mode}:{'residual' if residual else 'direct'}";w,params=fit_select(x,y,prior,folds,residual)
                receipts[h]["calibration"][arm]=params;pred[arm]=predict(v,test_prior,w,params,residual)
        for arm,p in pred.items():
            for (name,t),a,b in zip(ids["Test"],p,truth,strict=True):
                tp=int((a&b).sum());fp=int((a&~b).sum());fn=int((~a&b).sum())
                rows.append(dict(seed=seed,index=name,tick=t,horizon=h,arm=arm,exact=bool(torch.equal(a,b)),bit=float((a==b).float().mean()),tp=tp,fp=fp,fn=fn))
    return dict(seed=seed,inventory=inventory,actual_source_ticks=ticks,receipts=receipts,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m)
    if len(prior)<12:raise RuntimeError("incomplete prior inventory")
    runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2423,2437):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_source_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for h in HORIZONS:
        for arm in ("persistence",)+tuple(f"{m}:{r}" for m in MODES for r in ("direct","residual")):
            rr=[r for r in rows if r["horizon"]==h and r["arm"]==arm];tp=sum(r["tp"] for r in rr);fp=sum(r["fp"] for r in rr);fn=sum(r["fn"] for r in rr)
            metrics[f"{h}:{arm}"]=dict(n=len(rr),exact=sum(r["exact"] for r in rr),mean_bit=sum(r["bit"] for r in rr)/len(rr),micro_f1=2*tp/max(1,2*tp+fp+fn))
    s=dict(metrics=metrics,actual_source_ticks=sum(r["actual_source_ticks"] for r in runs),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
