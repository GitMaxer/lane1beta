#!/usr/bin/env python3
"""V220 frozen visual-timed solver dispatch on matched acoustic native count replay."""
from __future__ import annotations
import argparse,hashlib,json,sys,time,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_local_resource_soma import simulate
from tools.probes.deep_research_v_shd_native_memory import manifest,DIM,event_bins
from ziwago.research.exact_count_replay import ExactCountReplay
from ziwago.research.streaming_count_ridge import fit_count_stream
from ziwago.research.streaming_count_dual import fit_count_dual
from ziwago.research.count_bitset_gram import fit_bitset_dual,gram
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,prior,seed,policy=None):
    g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};ticks=spikes=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as tr,h5py.File(path/"shd_test.h5","r") as te:
        for split,f in (("train",tr),("test",te)):
            rows=[]
            for r in prior["inventory"]:
                if r["split"]!=split:continue
                n=r["index"];x,total,cropped=event_bins(f["spikes/times"][n],f["spikes/units"][n])
                if data_sha256(x)!=r["input_sha256"] or cropped:raise RuntimeError("matched recording drift")
                ftr,_,s=simulate(seed,x,torch.ones(DIM),w,False);spikes+=s;ticks+=len(x)
                if data_sha256(ftr)!=r["native_feature_sha256"]:raise RuntimeError("matched native feature drift")
                rows.append((r["label"],ftr[2*DIM:].clone()))
            data[split]=rows
    y=torch.nn.functional.one_hot(torch.tensor([r[0] for r in data["train"]]),20).float();x=torch.stack([r[1] for r in data["train"]]);tx=torch.stack([r[1] for r in data["test"]]);ty=torch.tensor([r[0] for r in data["test"]]);rng=np.random.default_rng(seed)
    old=y.argmax(1)<10;oldx=x[old];newx=x[~old];oldy=y[old];newy=y[~old];results=[]
    for n in (10,20,30):
        # Matched fixed deterministic class-balanced subset from original source only.
        oi=torch.cat([(oldy.argmax(1)==k).nonzero().flatten()[:n//10] for k in range(10)])
        ni=torch.cat([(newy.argmax(1)==k).nonzero().flatten()[:n//10] for k in range(10,20)])
        a=ExactCountReplay(oldx[oi],60);b=ExactCountReplay(newx[ni],60);oy=oldy[oi];ny=newy[ni];nx=newx[ni];ref=fit(torch.cat((oldx[oi],nx)),torch.cat((oy,ny)));p=scores(tx,ref)
        # Challenge bounded temporary blocks with a tiny budget; compare independent exact float Gram.
        gr,_=gram(a,b,pair_budget_bytes=128);ge=float((gr-(oldx[oi].double()@nx.double().T+1)).abs().max())
        for chunk in (1,4,8,16,30):
            methods={"primal":lambda:fit_count_stream(a,oy,nx,ny,chunk),"dual":lambda:fit_count_dual(a,oy,nx,ny,chunk),"bitset":lambda:fit_bitset_dual(a,b,oy,ny,chunk)}
            timings={k:[] for k in methods};weights={};reports={}
            for rep in range(6):
                for k in rng.permutation(list(methods)):
                    k=str(k);start=time.perf_counter_ns();w,r=methods[k]();elapsed=time.perf_counter_ns()-start
                    if rep:timings[k].append(elapsed)
                    weights[k]=w;reports[k]=r
            for k,w in weights.items():
                z=scores(tx,w);err=float((z-p).abs().max())
                if err>1e-5 or not torch.equal(z.argmax(1),p.argmax(1)):raise RuntimeError("native rate solve parity failure")
            med={k:float(np.median(v)) for k,v in timings.items()};best=min(med,key=med.get);key=f"{n}:{chunk}";chosen=best if policy is None else policy[key]
            results.append(dict(key=key,n_per_stage=n,chunk=chunk,median_ns=med,chosen=chosen,actual_fastest=best,regret=med[chosen]/med[best],gram_max_error=ge,reports=reports,correct=int((p.argmax(1)==ty).sum()),predictions=ty.numel()))
    return dict(seed=seed,actual_native_ticks=ticks,actual_native_spikes=spikes,rows=results,policy={r["key"]:r["chosen"] for r in results})
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--visual-policy",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);src=json.loads(a.matched_inventory.read_text())
    if src["asset_hashes"]!=m:raise ValueError("matched manifest drift")
    policy=json.loads(a.visual_policy.read_text())["policy"];rr=[]
    for p in src["runs"]:
        r=run(a.assets,p,p["seed"],policy);rr.append(r);print(p["seed"],r["policy"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(dict(matched_source=str(a.matched_inventory),runs=rr,release_permitted=False),indent=2)+"\n")
    v=[x for r in rr for x in r["rows"]];s=dict(actual_native_ticks=sum(r["actual_native_ticks"] for r in rr),actual_native_spikes=sum(r["actual_native_spikes"] for r in rr),reserve_cases=len(v),fastest_matches=sum(r["chosen"]==r["actual_fastest"] for r in v),mean_regret=float(np.mean([r["regret"] for r in v])),max_regret=max(r["regret"] for r in v),max_gram_error=max(r["gram_max_error"] for r in v),policy=policy,release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
