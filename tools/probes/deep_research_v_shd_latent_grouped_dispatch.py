#!/usr/bin/env python3
"""V250 exact archived native acoustic rate+latency statistical revision."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,DIM,BINS,event_bins,split_indices
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.native_count_latency_archive import native_count_latency,decode_latency,NativeCountLatencyArchive
from ziwago.research.onebit_replay import OneBitReplay
from ziwago.research.sparse_latency_archive import SparseLatencyArchive
from ziwago.research.latent_stats_revision import LatentStatsRevision
from ziwago.research.latent_dual_revision import LatentDualRevision
from ziwago.research.latent_code_gram import LatentCodeGram
import time
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def extract(seed,x,w):
    syn=GenesisSynapse(DIM,64,USSynapseCfg(density=.1),seed=seed);syn.mask.copy_(w>0);syn._invalidate_mask_cache();syn.w_slow.copy_(2.*w);syn.w_fast.zero_();syn.externally_clocked=True;syn.learning_enabled=False;syn.glutamine_rate=16.
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64);events=[]
    for v in x:
        out=pool.step(syn.drive(v[None]),zero,zero,capture_refractory_dwell=True);r=out.refractory_dwell_summary
        if not r["valid"] or r["emitted_supra_count"]!=int(out.s.sum()) or not bool(((out.s==0)|(out.s==1)).all()):raise RuntimeError("native comparator receipt")
        events.append(out.s[0].clone());syn.advance_time(1.,s_pre=v.clamp(0,.35),s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=True)
    s=torch.stack(events);n=len(s)//2;c0,l0=native_count_latency(s[:n]);c1,l1=native_count_latency(s[n:]);c=torch.cat((c0,c1));l=torch.cat((l0,l1))
    return c,l,int(s.sum()),data_sha256(s)
@torch.no_grad()
def run(path,prior,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};inv=[];ticks=spikes=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as trf,h5py.File(path/"shd_test.h5","r") as tef:
        for split,f in (("train",trf),("test",tef)):
            rows=[]
            for r in prior["inventory"]:
                if r["split"]!=split or r.get("role")=="excluded_cropped":continue
                i=r["index"];x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
                if data_sha256(x)!=r["input_sha256"] or cropped:raise RuntimeError("matched recording drift")
                c,l,s,sha=extract(seed,x,w);ticks+=len(x);spikes+=s
                if sha!=r["native_raster_sha256"]:raise RuntimeError("matched native raster drift")
                inv.append(r);rows.append((i,r["label"],c,l))
            data[split]=rows
    tr=data["train"];te=data["test"];n=BINS//2;labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);y=torch.nn.functional.one_hot(labels,20).float();tc=torch.stack([r[2] for r in te]);tlcode=torch.stack([r[3] for r in te]);c=torch.stack([r[2] for r in tr]);l=torch.stack([r[3] for r in tr]);old=labels<10;new=~old
    archive=SparseLatencyArchive(c,l,n);dc,dl=archive.restore();fl=decode_latency(l,n);tf=decode_latency(tlcode,n)
    if not torch.equal(dc,c) or not torch.equal(dl,fl):raise RuntimeError("exact archived features mismatch")
    x=torch.cat((c,fl),1);tx=torch.cat((tc,tf),1)
    # Real native feature archive and same active receipts; repeated solver
    # timing independent of acquisition, fixed source groups, bounded chunk.
    import random,statistics
    src=[r[0] for r in tr];labs=labels.tolist();classes=y.shape[1];oldids=old.nonzero().flatten().tolist();newids=new.nonzero().flatten().tolist();removedids=oldids[::3]
    start=time.perf_counter_ns();compiled=LatentCodeGram(archive,chunk=8);index_build_ns=time.perf_counter_ns()-start
    methods=[1,2,4,8,16,32,"primal"];timed={str(k):[] for k in methods};peaks={};weights={}
    for trial in range(5):
        order=methods.copy();random.Random(seed+trial).shuffle(order)
        for k in order:
            l=LatentStatsRevision(archive,src,labs,classes) if k=="primal" else LatentDualRevision(archive,src,labs,classes,chunk=k,gram_index=compiled,grouped_reader=True)
            a=time.perf_counter_ns();u=l.revise(add=tuple((i,l.receipt(i)) for i in oldids),expected_sha256=l.sha256());b=time.perf_counter_ns()
            v=l.revise(add=tuple((i,l.receipt(i)) for i in newids),expected_sha256=l.sha256());c0=time.perf_counter_ns()
            z=l.revise(retract=tuple((i,l.receipt(i)) for i in removedids),expected_sha256=l.sha256());d0=time.perf_counter_ns()
            if trial:
                timed[str(k)].append(dict(old_ns=b-a,joint_ns=c0-b,retract_ns=d0-c0,total_ns=d0-a))
            peaks[str(k)]=dict(design_bytes=0,stats_bytes=(l.g.numel()+l.h.numel())*8) if k=="primal" else l.report()
            if str(k) not in weights:weights[str(k)]=(u.clone(),v.clone(),z.clone())
    ref=weights["primal"];sweep={}
    for k in timed:
        err=max(float((a-b).abs().max()) for a,b in zip(weights[k],ref))
        if err>1e-6 or any(not torch.equal(scores(tx,a).argmax(1),scores(tx,b).argmax(1)) for a,b in zip(weights[k],ref)):raise RuntimeError("actual grouped dispatch parity")
        med={name:statistics.median(r[name] for r in timed[k]) for name in timed[k][0]};sweep[k]=dict(median=med,peak=peaks[k],max_weight_delta=err,trials=timed[k])
    primal=LatentStatsRevision(archive,[r[0] for r in tr],labels.tolist(),20);start=time.perf_counter_ns();index=LatentCodeGram(archive,chunk=8);index_ns=time.perf_counter_ns()-start;ledger=LatentDualRevision(archive,[r[0] for r in tr],labels.tolist(),primal.classes,chunk=8,gram_index=index,grouped_reader=True);timings={"index_ns":index_ns,"index_bytes":index.index_bytes,"peak_integer_build_bytes":index.max_build_code_bytes};oldidx=old.nonzero().flatten().tolist();newidx=new.nonzero().flatten().tolist();active=[];rows=[];details={};refusals=0
    def revise(stage,add=(),retract=()):
        t=time.perf_counter_ns();p=primal.revise(add=tuple((i,primal.receipt(i)) for i in add),retract=tuple((i,primal.receipt(i)) for i in retract),expected_sha256=primal.sha256());mid=time.perf_counter_ns()
        q=ledger.revise(add=tuple((i,ledger.receipt(i)) for i in add),retract=tuple((i,ledger.receipt(i)) for i in retract),expected_sha256=ledger.sha256());end=time.perf_counter_ns()
        if not torch.allclose(p,q,atol=1e-6,rtol=0.):raise RuntimeError("actual dual/primal weight mismatch")
        timings[stage]=dict(primal_ns=mid-t,dual_ns=end-mid,primal_stats_bytes=(primal.g.numel()+primal.h.numel())*8,dual_weight_delta=float((p-q).abs().max()),**ledger.report())
        return q
    def verify(stage,w):
        xx=x[active];yy=y[active];ref=fit(xx,yy);p=scores(tx,w);q=scores(tx,ref);err=float((p-q).abs().max())
        if err>1e-5 or not torch.equal(p.argmax(1),q.argmax(1)):raise RuntimeError("exact revised statistical parity")
        gram_ref=torch.cat((xx,torch.ones(len(xx),1)),1).double();gram_err=float((ledger.k-gram_ref@gram_ref.T).abs().max())
        if gram_err>1e-10:raise RuntimeError("actual direct code Gram mismatch")
        details[stage]=dict(gram_error=gram_err,active=len(active),max_weight_delta=float((w-ref).abs().max()),max_logit_delta=err,state_sha256=ledger.sha256())
        for (i,label,_,_),v in zip(te,p,strict=True):rows.append(dict(seed=seed,index=i,label=label,group="old" if label<10 else "new",stage=stage,prediction=int(v.argmax()),correct=int(v.argmax())==label))
    w=revise("old",add=oldidx);active.extend(oldidx);verify("old",w)
    w=revise("joint",add=newidx);active.extend(newidx);verify("joint",w)
    bad=ledger.sha256()
    try:ledger.revise(retract=((oldidx[0],"0"*64),),expected_sha256=bad)
    except ValueError:refusals+=1
    else:raise RuntimeError("wrong source admitted")
    if ledger.sha256()!=bad:raise RuntimeError("non-atomic rejection")
    removed=oldidx[::3];w=revise("retracted",retract=removed);active=[i for i in active if i not in removed];verify("retracted",w)
    try:ledger.revise(add=((removed[0],ledger.receipt(removed[0])),),expected_sha256=ledger.sha256())
    except ValueError:refusals+=1
    else:raise RuntimeError("retracted source replay admitted")
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,archive=archive.report(),details=details,timings=timings,sweep=sweep,index_build_ns=index_build_ns,refusals=refusals,removed=len(removed),rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);prior=json.loads(a.matched_inventory.read_text());runs=[];rows=[]
    if prior["asset_hashes"]!=m:raise ValueError("matched manifest drift")
    for p in prior["runs"]:
        seed=p["seed"];r=run(a.assets,p,seed);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_native_ticks"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,matched_source=str(a.matched_inventory),repeat_source_intentional=True,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for stage in ("old","joint","retracted"):
        for group in ("old","new"):
            v=[r for r in rows if (r["stage"],r["group"])==(stage,group)];metrics[f"{stage}:{group}"]=dict(n=len(v),correct=sum(r["correct"] for r in v))
    # Freeze source calibration chunk choice for each logical solve-design budget;
    # reserve independently tests it. Not total allocator peak.
    dispatch={}
    for budget in (8192,16384,32768,65536):
        feasible=[k for k,v in runs[0]["sweep"].items() if k!="primal" and v["peak"]["peak_design_bytes"]<=budget]
        if not feasible:continue
        choice=min(feasible,key=lambda k:runs[0]["sweep"][k]["median"]["total_ns"])
        r=runs[1]["sweep"];best=min(feasible,key=lambda k:r[k]["median"]["total_ns"])
        dispatch[str(budget)]=dict(chosen=choice,reserve_best=best,reserve_regret=r[choice]["median"]["total_ns"]/r[best]["median"]["total_ns"],source_cold_ns=runs[0]["sweep"][choice]["median"]["total_ns"]+runs[0]["index_build_ns"],reserve_cold_ns=r[choice]["median"]["total_ns"]+runs[1]["index_build_ns"],reserve_primal_ns=r["primal"]["median"]["total_ns"])
    s=dict(dispatch=dispatch,sweeps=[r["sweep"] for r in runs],index_build_ns=[r["index_build_ns"] for r in runs],metrics=metrics,archives=[r["archive"] for r in runs],details=[r["details"] for r in runs],timings=[r["timings"] for r in runs],refusals=sum(r["refusals"] for r in runs),removed=sum(r["removed"] for r in runs),actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
