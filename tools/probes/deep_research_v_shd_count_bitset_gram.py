#!/usr/bin/env python3
"""V214 matched acoustic direct packed count-bitset Gram."""
from __future__ import annotations
import argparse,json,sys,hashlib,zipfile,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,DIM,BINS,event_bins
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from tools.probes.deep_research_v_shd_local_resource_soma import simulate
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.research.onebit_replay import OneBitReplay
from ziwago.research.exact_count_replay import ExactCountReplay
from ziwago.research.streaming_count_dual import fit_count_dual
from ziwago.research.count_bitset_gram import fit_bitset_dual,gram
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,prior_run,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};inv=[];spikes=0;ticks=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as trf,h5py.File(path/"shd_test.h5","r") as tef:
        for split,f in (("train",trf),("test",tef)):
            rows=[]
            for r in prior_run["inventory"]:
                if r["split"]!=split:continue
                n=r["index"];x,total,cropped=event_bins(f["spikes/times"][n],f["spikes/units"][n])
                if data_sha256(x)!=r["input_sha256"] or cropped:raise RuntimeError("matched recording drift")
                ftr,_,s=simulate(seed,x,torch.ones(DIM),w,False);spikes+=s;ticks+=len(x)
                if data_sha256(ftr)!=r["native_feature_sha256"]:raise RuntimeError("matched native feature drift")
                inv.append(r);rows.append((n,r["label"],ftr))
            data[split]=rows
    tr=data["train"];te=data["test"];labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);y=torch.nn.functional.one_hot(labels,20).float();ty=torch.nn.functional.one_hot(tl,20).float();x=torch.stack([r[2] for r in tr]);tx=torch.stack([r[2] for r in te]);old=labels<10;new=~old;rows=[];details={}
    xx=x[:,2*DIM:];tt=tx[:,2*DIM:];a=ExactCountReplay(xx[old],60);old_y=y[old];new_x=xx[new];new_y=y[new]
    start=time.perf_counter_ns();ref=fit(xx,y);ref_ns=time.perf_counter_ns()-start;expected=scores(tt,ref)
    # After archive construction keep no separate dense old rate matrix in streamed fit.
    b=ExactCountReplay(new_x,60);g,codebytes=gram(a,b);gref=a.restore(a.source_sha256,a.archive_sha256).double()@new_x.double().T+1.;gram_error=float((g-gref).abs().max());del xx,x,tr,data
    for chunk in (1,4,8,16,30):
        start=time.perf_counter_ns();_,baseline=fit_count_dual(a,old_y,new_x,new_y,chunk);baseline_ns=time.perf_counter_ns()-start
        start=time.perf_counter_ns();w,receipt=fit_bitset_dual(a,b,old_y,new_y,chunk);elapsed=time.perf_counter_ns()-start;p=scores(tt,w)
        details[str(chunk)]=dict(**receipt,reference_ns=ref_ns,ordinary_dual_ns=baseline_ns,direct_bitset_ns=elapsed,ordinary_dual_payload_bytes=baseline["decoded_payload_bytes"],gram_max_error=gram_error,max_weight_delta=float((w-ref).abs().max()),max_logit_delta=float((p-expected).abs().max()),prediction_equal=int((p.argmax(1)==expected.argmax(1)).sum()),n=len(p),archive=a.report(),dense_design_bytes=len(y)*(new_x.shape[1]+1)*8,primal_normal_equation_bytes=((new_x.shape[1]+1)**2+(new_x.shape[1]+1)*y.shape[1])*8)
        for (i,label,_),v in zip(te,p,strict=True):rows.append(dict(seed=seed,index=i,label=label,group="old" if label<10 else "new",chunk=chunk,prediction=int(v.argmax()),correct=int(v.argmax())==label))
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,details=details,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);prior=json.loads(a.matched_inventory.read_text());runs=[];rows=[]
    if prior["asset_hashes"]!=m:raise ValueError("matched source manifest drift")
    for p in prior["runs"]:
        seed=p["seed"];r=run(a.assets,p,seed);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_native_ticks"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,matched_source=str(a.matched_inventory),repeat_source_intentional=True,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for chunk in (1,4,8,16,30):
        for group in ("old","new"):
            v=[r for r in rows if (r["chunk"],r["group"])==(chunk,group)];metrics[f"{chunk}:{group}"]=dict(n=len(v),correct=sum(r["correct"] for r in v))
    s=dict(metrics=metrics,details=[r["details"] for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
