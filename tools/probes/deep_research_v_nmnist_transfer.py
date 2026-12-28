#!/usr/bin/env python3
"""V75 public N-MNIST official train/test transfer of detached memory arms."""
from __future__ import annotations
import argparse,hashlib,json,re,sys,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.research.nmnist_events import event_bins,DIM,BINS
from tools.probes.deep_research_v_shd_legendre_memory import extract,ARMS
from tools.probes.deep_research_v_shd_native_memory import file_digest,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256,predict_readout
from tools.probes.deep_research_v_shd_temporal_robustness import train_readout
MD5={"Train":"20959b8e626244a1b502305a9e6e2031","Test":"69ca8762b2fe404d9b9bad1103e97832"}
SHA256={"Train":"1a54ee392a5e5082a0bef52911cd9211f63b950a4905ccd8890553804d3335f9","Test":"6ecfd5d85dbb49a631961d8dc3101871c5be53e645004ee34064f6557d169f09"}
KINDS=("base","onset_delay","interior_gap")
def padded(x,kind):
    zero=torch.zeros(12,DIM)
    if kind=="base":return torch.cat((x,zero,zero))
    if kind=="onset_delay":return torch.cat((zero,zero,x))
    if kind=="interior_gap":return torch.cat((x[:BINS//2],zero,x[BINS//2:],zero))
    raise ValueError("invalid view")
def manifest(path):
    out={}
    for s in MD5:
        z=path/(s+".zip")
        if file_digest(z,"md5")!=MD5[s] or file_digest(z,"sha256")!=SHA256[s]:raise ValueError("public archive digest mismatch")
        out[s]=dict(md5=MD5[s],sha256=SHA256[s])
    return out
@torch.no_grad()
def run(path,seed,train_per=12,test_per=6):
    m=manifest(path);rng=np.random.default_rng(seed)
    owner=DualHippocampus(HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64),input_dim=DIM,seed=seed)
    owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot);alphas=owner.laplace.alphas.clone()
    features={arm:{k:[] for k in KINDS} for arm in ARMS};rows=[];exclusions=[];ticks=0;seen=set()
    for split,quota,expected in (("Train",train_per,60000),("Test",test_per,10000)):
        with zipfile.ZipFile(path/(split+".zip")) as z:
            names=[n for n in z.namelist() if re.fullmatch(fr"{split}/[0-9]/[0-9]+\.bin",n)]
            if len(names)!=expected or len(set(names))!=expected:raise RuntimeError("archive inventory mismatch")
            for label in range(10):
                selected=0
                for n in rng.permutation(sorted(v for v in names if int(v.split("/")[1])==label)):
                    if selected>=quota:break
                    raw=z.read(n);h=hashlib.sha256(raw).hexdigest()
                    if h in seen:raise RuntimeError("duplicate recording contents")
                    seen.add(h);stream,receipt=event_bins(raw)
                    row=dict(name=str(n),split=split,label=label,sha256=h,**receipt)
                    if receipt["cropped"]:exclusions.append(row);continue
                    rows.append(row|dict(fold=selected%3));selected+=1
                    for k in KINDS:
                        v=padded(stream,k)
                        if not torch.equal(v[v.count_nonzero(dim=1)>0],stream[stream.count_nonzero(dim=1)>0]):raise RuntimeError("view event order changed")
                        f=extract(owner,snapshot,base,v,alphas)
                        for arm in ARMS:features[arm][k].append(f[arm])
                        ticks+=len(v)
                if selected!=quota:raise RuntimeError("insufficient balanced duration inventory")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("final owner rollback mismatch")
    tr=[i for i,r in enumerate(rows) if r["split"]=="Train"];te=[i for i,r in enumerate(rows) if r["split"]=="Test"]
    y=torch.nn.functional.one_hot(torch.tensor([r["label"] for r in rows]),10).float()
    results=[];calibration={}
    for arm in ARMS:
        f={k:torch.stack(features[arm][k]) for k in KINDS}
        for aug in (False,True):
            # preassigned stratified train-recording folds only, no test groups used
            model,cal=train_readout(f["base"][tr],f["onset_delay"][tr],y[tr],[rows[i]["fold"] for i in tr],aug)
            calibration[f"{arm}:{aug}"]=cal
            for k in KINDS:
                pred=predict_readout(model,f[k][te]).argmax(1)
                for i,p in zip(te,pred.tolist(),strict=True):
                    results.append(dict(name=rows[i]["name"],label=rows[i]["label"],arm=arm,augmented=aug,transform=k,prediction=p,correct=p==rows[i]["label"]))
    return dict(asset_hashes=m,seed=seed,train_rows=len(tr),test_rows=len(te),unique_input_events=sum(r["events"] for r in rows),total_input_event_presentations=3*sum(r["events"] for r in rows),native_local_ticks=ticks,inventory=rows,exclusions=exclusions,calibration=calibration,results=results,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1657);a=p.parse_args()
    torch.set_num_threads(1);r=run(a.assets,a.seed);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    summary={k:r[k] for k in ("train_rows","test_rows","unique_input_events","total_input_event_presentations","native_local_ticks")}
    summary["metrics"]={f"{arm}:{aug}:{kind}":sum(x["correct"] for x in r["results"] if x["arm"]==arm and x["augmented"]==aug and x["transform"]==kind) for arm in ARMS for aug in (False,True) for kind in KINDS}
    (d/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(summary)
if __name__=="__main__":main()
