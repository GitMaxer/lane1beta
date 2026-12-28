#!/usr/bin/env python3
"""V157 actual native soma-spike first-latency/rate readouts on fresh N-MNIST."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from tools.probes.deep_research_v_shd_temporal_robustness import train_readout, predict_readout
from ziwago.research.nmnist_events import event_bins,DIM
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.research.native_ttfs import encode_spikes
from ziwago.organism.trainer_handoff import data_sha256
MODES=("rate","early_rate","first_abs","first_sensor","first_native","hybrid","rate_duplicate")
VIEWS=("base","delay","gain","dropout")
@torch.no_grad()
def extract(x,w):
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64);rows=[];spikes=0
    onset=int(x.norm(dim=1).gt(0).to(torch.int64).argmax()) if x.norm()>0 else 0
    for v in x:
        ampa=(.8*(w@v))[None];out=pool.step(ampa,zero,zero,capture_refractory_dwell=True)
        s=out.refractory_dwell_summary
        if not s["valid"] or s["emitted_supra_count"]!=int(out.s.sum()):raise RuntimeError("native comparator receipt mismatch")
        rows.append(out.s[0].clone());spikes+=int(out.s.sum())
    ss=torch.stack(rows)
    return {m:encode_spikes(ss,onset,m) for m in MODES},dict(physical_ticks=len(x),spikes=spikes,active_cells=int(ss.any(0).sum()),pre_onset_spikes=int(ss[:onset].sum()),onset=onset,spike_sha256=data_sha256(ss))
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);perm=torch.randperm(DIM,generator=g)
    eye=torch.eye(DIM);w=torch.cat((eye,(eye+eye[perm])*.5));inventory=[];data={m:{v:[] for v in VIEWS} for m in MODES};ticks=spikes=0;rows=[]
    for split,quota in (("Train",8),("Test",4)):
        with zipfile.ZipFile(path/(split+".zip")) as f:
            names=[n for n in f.namelist() if n.endswith(".bin") and n not in ex]
            for label in range(10):
                selected=0
                for name in rng.permutation(sorted(n for n in names if int(n.split("/")[1])==label)):
                    name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
                    if h in hashes or rc["cropped"]:continue
                    hashes.add(h);z=torch.zeros(12,DIM);d=x.clone();drop=torch.randperm(DIM,generator=g)[:2];d[:,drop]=0.
                    vx={"base":torch.cat((x,z,z)),"delay":torch.cat((z,x,z)),"gain":torch.cat((x*1.25,z,z)),"dropout":torch.cat((d,z,z))}
                    row=dict(index=name,split=split,label=label,sha256=h,events=rc["events"],fold=selected%3,receipts={})
                    for v in VIEWS:
                        feat,receipt=extract(vx[v],w);row["receipts"][v]=receipt;ticks+=receipt["physical_ticks"];spikes+=receipt["spikes"]
                        for m in MODES:data[m][v].append(feat[m])
                    inventory.append(row);selected+=1
                    if selected==quota:break
                if selected!=quota:raise RuntimeError("insufficient balanced actual inventory")
    tr=[i for i,r in enumerate(inventory) if r["split"]=="Train"];te=[i for i,r in enumerate(inventory) if r["split"]=="Test"]
    y=torch.nn.functional.one_hot(torch.tensor([r["label"] for r in inventory]),10).float();cal={}
    for m in MODES:
        f={v:torch.stack(data[m][v]) for v in VIEWS}
        for aug in (False,True):
            model,receipt=train_readout(f["base"][tr],f["delay"][tr],y[tr],[inventory[i]["fold"] for i in tr],aug);cal[f"{m}:{aug}"]=receipt
            for v in VIEWS:
                p=predict_readout(model,f[v][te]).argmax(1)
                for i,k in zip(te,p.tolist(),strict=True):rows.append(dict(seed=seed,index=inventory[i]["index"],label=inventory[i]["label"],view=v,arm=m,augmented=aug,prediction=k,correct=k==inventory[i]["label"]))
    return dict(seed=seed,inventory=inventory,actual_native_pool_ticks=ticks,actual_native_spikes=spikes,cell_ticks=ticks*64,projection_sha256=data_sha256(w),calibration=cal,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2897,2903):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_pool_ticks"],r["actual_native_spikes"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for m in MODES:
        for aug in (False,True):
            for v in VIEWS:
                rr=[r for r in rows if (r["arm"],r["augmented"],r["view"])==(m,aug,v)];metrics[f"{m}:{aug}:{v}"]=dict(n=len(rr),correct=sum(r["correct"] for r in rr))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_native_pool_ticks","actual_native_spikes","cell_ticks")},release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
