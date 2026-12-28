#!/usr/bin/env python3
"""V241 train-only DG usage homeostasis + native CA3 recall control factorial."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,itertools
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
from ziwago.research.ca3_inhibitory_bias import inhibitory_matrix
from ziwago.research.dg_homeostatic_threshold import update
from tools.probes.deep_research_v_dg_threshold_homeostasis import collect
@torch.no_grad()
def run(path,ex,hashes,seed):
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=128,dg_sparsity=.04);owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snap=export_runtime_tree(owner);sha=data_sha256(snap);threshold=torch.zeros(cfg.n_dg);k=max(1,int(cfg.dg_sparsity*cfg.n_dg))
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed+7);inv=[];streams=[];ticks=writes=calls=steps=0
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);stream=normalize_stream(x,"channel_fast");role="dg_calibration" if len(streams)<10 else "ca3_calibration" if len(streams)<22 else "stored" if len(streams)<34 else "novel"
            inv.append(dict(index=name,split="Train",sha256=h,events=rc["events"],role=role));streams.append((name,role,stream))
            if len(streams)==42:break
    if len(streams)!=42:raise RuntimeError("insufficient recordings")
    for epoch in range(3):
        for _,_,x in streams[:10]:
            _,u=collect(owner,snap,sha,x,threshold);ticks+=len(x);threshold=update(threshold,u,len(x),k)
    orders=[torch.randperm(cfg.n_ca3,generator=g) for _ in streams[10:]]
    def store(rr):
        nonlocal writes
        hp=DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic
        for n,role,raw,truth,q in rr:
            if raw is None:continue
            before=hp.w_ca3.clone();cnt=hp.n_stored;hp.reset_ca3_sequence();hp.ca3_store(raw)
            if hp.n_stored!=cnt+1 or hp.w_ca3_assoc.count_nonzero() or hp.w_ca3_seq.count_nonzero():raise RuntimeError("native write mismatch")
            decay=hp.capacity/(hp.capacity+1.) if cnt>=hp.capacity else 1.;hp.w_ca3.copy_(storkey_update(before,hp._binarize(raw).reshape(-1),decay=decay,strength=1.));writes+=1
        return hp
    grids={};selected={};rows=[]
    for dg,th in (("fixed",torch.zeros_like(threshold)),("homeostat",threshold)):
        items=[]
        for (n,role,x),order in zip(streams[10:],orders,strict=True):
            a,_=collect(owner,snap,sha,x,th);ticks+=len(x)
            if a is None:items.append((n,role,None,None,None));continue
            truth=a["bin"].reshape(-1)>0;pos=order[truth[order]];q=torch.zeros(cfg.n_ca3);q[pos[:max(1,len(pos)//2)]]=1;items.append((n,role,a["raw"],truth,q))
        cal=store(items[:12]);w0=cal.w_ca3.clone();grid=[];best=None
        for inh,cue in itertools.product((0.,.25,.5,1.),(.1,.5,1.)):
            cal.w_ca3.copy_(inhibitory_matrix(w0,inh));corr=outside=missed=0;n=0
            for _,_,raw,truth,q in items[:12]:
                if raw is None:continue
                p=cal.ca3_retrieve(q[None],cue_gain=cue).bool()[0];calls+=1;steps+=cal.ca3_metrics()["n_steps"];corr+=int(torch.equal(p,truth));outside+=int((p&~truth).sum());missed+=int((truth&~p).sum());n+=1
            r=dict(inhibition=inh,cue_gain=cue,exact=corr,outside=outside,missed=missed,available=n);grid.append(r);key=(corr,-outside-missed,-inh,-cue)
            if best is None or key>best[0]:best=(key,r)
        grids[dg]=grid;selected[dg]=best[1]
        hp=store(items[12:24]);base=hp.w_ca3.clone();known=torch.stack([r[3] for r in items[12:24] if r[3] is not None])
        for arm,inh,cue in (("fixed",0.,.1),("selected",best[1]["inhibition"],best[1]["cue_gain"])):
            hp.w_ca3.copy_(inhibitory_matrix(base,inh))
            for name,role,raw,truth,q in items[12:]:
                if raw is None:
                    rows.append(dict(seed=seed,index=name,role=role,dg=dg,recall=arm,available=False,exact=False,outside=0,missed=0,novel_distinct=False,false_known=False));continue
                p=hp.ca3_retrieve(q[None],cue_gain=cue).bool()[0];calls+=1;steps+=hp.ca3_metrics()["n_steps"];nov=role=="novel" and not bool((known==truth).all(1).any())
                rows.append(dict(seed=seed,index=name,role=role,dg=dg,recall=arm,available=True,exact=bool(torch.equal(p,truth)),outside=int((p&~truth).sum()),missed=int((truth&~p).sum()),novel_distinct=nov,false_known=bool(nov and (known==p).all(1).any())))
        hp.w_ca3.copy_(base)
    load_runtime_tree(owner,snap,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=sha:raise RuntimeError("owner rollback")
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_writes=writes,actual_native_retrievals=calls,actual_native_iterations=steps,grid=grids,selected=selected,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (4003,4007):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["selected"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for dg in ("fixed","homeostat"):
        for arm in ("fixed","selected"):
            v=[r for r in rows if (r["dg"],r["recall"])==(dg,arm)];known=[r for r in v if r["role"]=="stored"];novel=[r for r in v if r["novel_distinct"]]
            metrics[f"{dg}:{arm}"]=dict(known=len(known),exact=sum(r["exact"] for r in known),missing=sum(not r["available"] for r in known),outside=sum(r["outside"] for r in known),missed=sum(r["missed"] for r in known),novel_distinct=len(novel),false_known=sum(r["false_known"] for r in novel))
    s=dict(metrics=metrics,selected=[r["selected"] for r in runs],counts={k:sum(r[k] for r in runs) for k in ("actual_native_ticks","actual_native_writes","actual_native_retrievals","actual_native_iterations")},release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
