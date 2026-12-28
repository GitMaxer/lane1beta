#!/usr/bin/env python3
"""V228 source-selected DG homeostasis using native perturbation separation."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import DIM,event_bins
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.storkey_ca3 import storkey_update
from ziwago.research.dg_homeostatic_threshold import update
ARMS=("fixed","homeostat","selected","shuffled")
@torch.no_grad()
def collect(owner,snap,sha,x,threshold):
    load_runtime_tree(owner,snap,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=sha:raise RuntimeError("native source rollback")
    h=owner.episodic;h.dg_thresh.copy_(threshold);usage=torch.zeros_like(h.dg_usage);obs=None
    for t,v in enumerate(x):
        tick=owner.tick_n;sub=h.tick_n
        out=owner.tick(v,ach=.7,adenosine=.1,learn=False,token_event=bool(v.norm()))
        if owner.tick_n!=tick+1 or h.tick_n!=sub+1:raise RuntimeError("native physical tick mismatch")
        dg=out.hippo.dg.detach().clone();usage+=dg.reshape(-1,len(usage)).sum(0)
        if t==50:
            raw=torch.relu(h.dg_to_ca3_sparse(dg))*(.5+.5*.7)
            if h._has_informative_ca3_pattern(raw):obs=dict(raw=raw.clone(),bin=h._binarize(raw).clone(),dg=dg)
    return obs,usage
@torch.no_grad()
def run(path,ex,hashes,seed):
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=128,dg_sparsity=.04)
    owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snap=export_runtime_tree(owner);sha=data_sha256(snap);k=max(1,int(cfg.dg_sparsity*cfg.n_dg));threshold=torch.zeros(cfg.n_dg)
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed+7);inv=[];streams=[];ticks=0;rows=[]
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);stream=normalize_stream(x,"channel_fast");role="calibration" if len(streams)<15 else "stored" if len(streams)<27 else "novel"
            inv.append(dict(index=name,split="Train",sha256=h,events=rc["events"],role=role));streams.append((name,role,stream))
            if len(streams)==35:break
    if len(streams)!=35:raise RuntimeError("insufficient recordings")
    calibration=[];thresholds={}
    # Fit on 10 calibration recordings, select on 5 independent calibration
    # identities with actual native channel dropout, never stored/novel reserve.
    for eta in (0.,.2,.8,1.6):
        th=torch.zeros(cfg.n_dg)
        if eta:
            for epoch in range(3):
                acc=torch.zeros_like(th);dt=0
                for n,role,x in streams[:10]:
                    _,u=collect(owner,snap,sha,x,th);ticks+=len(x);th=update(th,u,len(x),k,eta=eta);acc+=u;dt+=len(x)
        thresholds[eta]=th
    dropidx=torch.randperm(DIM,generator=g)[:2]
    best=None
    for eta,th in thresholds.items():
        base=[];drop=[]
        for n,role,x in streams[10:15]:
            d=x.clone();d[:,dropidx]=0.;a,_=collect(owner,snap,sha,x,th);b,_=collect(owner,snap,sha,d,th);ticks+=2*len(x)
            if a is not None and b is not None:base.append(a["bin"].reshape(-1));drop.append(b["bin"].reshape(-1))
        if len(base)<2:score=-2.;same=-1.;cross=1.
        else:
            bb=torch.stack(base);dd=torch.stack(drop);same=float((bb*dd).mean());cross=float(((bb@bb.T)/cfg.n_ca3)[~torch.eye(len(bb),dtype=torch.bool)].mean());score=same-cross
        calibration.append(dict(eta=eta,same=same,cross=cross,score=score,available=len(base),threshold_sha256=data_sha256(th)))
        key=(score,len(base),-eta)
        if best is None or key>best[0]:best=(key,eta)
    threshold=thresholds[best[1]]
    controls={"fixed":thresholds[0.],"homeostat":thresholds[.8],"selected":threshold,"shuffled":threshold[torch.randperm(len(threshold),generator=g)]};details={};writes=calls=steps=0
    # matched positive retention via one independent randomized order per recording
    orders=[torch.randperm(cfg.n_ca3,generator=g) for _ in streams[15:]]
    for arm,th in controls.items():
        hp=DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic;obs=[];acc=torch.zeros_like(th)
        for n,role,x in streams[15:]:
            a,u=collect(owner,snap,sha,x,th);ticks+=len(x);acc+=u;obs.append(a)
            if role=="stored" and a is not None:
                before=hp.w_ca3.clone();cnt=hp.n_stored;hp.reset_ca3_sequence();hp.ca3_store(a["raw"])
                if hp.n_stored!=cnt+1 or hp.w_ca3_assoc.count_nonzero() or hp.w_ca3_seq.count_nonzero():raise RuntimeError("native write mismatch")
                decay=hp.capacity/(hp.capacity+1.) if cnt>=hp.capacity else 1.;hp.w_ca3.copy_(storkey_update(before,a["bin"].reshape(-1),decay=decay,strength=1.));writes+=1
        vals=torch.stack([a["bin"].reshape(-1) for a in obs[:12] if a is not None]);known=vals>0
        details[arm]=dict(stored=len(vals),usage_cells=int(acc.count_nonzero()),usage_std=float((acc/(sum(len(x) for _,_,x in streams[15:]))).std()),distinct_assemblies=len(torch.unique(vals,dim=0)),active_mean=float(known.float().mean()),mean_offdiag_cos=float(((vals@vals.T)/cfg.n_ca3)[~torch.eye(len(vals),dtype=torch.bool)].mean()),threshold_sha256=data_sha256(th))
        for (n,role,x),a,order in zip(streams[15:],obs,orders,strict=True):
            if a is None:
                rows.append(dict(seed=seed,index=n,role=role,arm=arm,available=False,exact=False,outside_positive=0,missed_positive=0,false_known=False,novel_distinct=False));continue
            xi=a["bin"].reshape(-1);truth=xi>0;pos=order[truth[order]];q=torch.zeros_like(xi);q[pos[:max(1,len(pos)//2)]]=1
            pred=hp.ca3_retrieve(q[None]).bool()[0];calls+=1;steps+=hp.ca3_metrics()["n_steps"];nov=role=="novel" and not bool((known==truth).all(1).any())
            rows.append(dict(seed=seed,index=n,role=role,arm=arm,available=True,exact=bool(torch.equal(pred,truth)),outside_positive=int((pred&~truth).sum()),missed_positive=int((truth&~pred).sum()),novel_distinct=nov,false_known=bool(nov and (known==pred).all(1).any())))
    load_runtime_tree(owner,snap,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=sha:raise RuntimeError("owner rollback")
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_writes=writes,actual_native_retrievals=calls,actual_native_iterations=steps,calibration=calibration,selected_eta=best[1],details=details,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3809,3821):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["details"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ARMS:
        v=[r for r in rows if r["arm"]==arm];known=[r for r in v if r["role"]=="stored"];novel=[r for r in v if r["novel_distinct"]]
        metrics[arm]=dict(known=len(known),exact=sum(r["exact"] for r in known),missing=sum(not r["available"] for r in known),outside_positive=sum(r["outside_positive"] for r in known),missed_positive=sum(r["missed_positive"] for r in known),novel_distinct=len(novel),false_known=sum(r["false_known"] for r in novel))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_native_ticks","actual_native_writes","actual_native_retrievals","actual_native_iterations")},release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
