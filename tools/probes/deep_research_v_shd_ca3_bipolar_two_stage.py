#!/usr/bin/env python3
"""Matched actual native early assembly, corrected binary-to-bipolar association seam."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,itertools
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,DIM,BINS,event_bins
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from tools.probes.deep_research_v_ca3_native_veto import capture,make_key
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.multimodal_assoc import AssociativeBank
from ziwago.research.ca3_masked_assoc import masked_ridge
from ziwago.research.ca3_inhibitory_bias import inhibitory_matrix
from ziwago.research.storkey_ca3 import storkey_update
@torch.no_grad()
def run(path,matched,seed):
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=128,dg_sparsity=.04);owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snap=export_runtime_tree(owner);sha=data_sha256(snap);rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed+7);inv=[];items=[];ticks=writes=calls=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as f:
        for rec in matched:
            name=rec["index"];x,total,cropped=event_bins(f["spikes/times"][name],f["spikes/units"][name])
            if cropped or data_sha256(x)!=rec["input_sha256"]:raise RuntimeError("matched source drift")
            d=x.clone();d[:,torch.randperm(DIM,generator=g)[:2]]=0.;obs={}
            for kind,v in (("base",x),("dropout",d)):
                obs[kind]=capture(owner,snap,sha,normalize_stream(v,"channel_fast"));ticks+=len(v)
            role="unusable" if not all(t in obs["base"] for t in (20,50)) else "calibration" if len(items)<12 else "stored" if len(items)<24 else "novel"
            inv.append(dict(index=name,split="train",input_sha256=data_sha256(x),events=total,speaker=int(f["extra/speaker"][name]),role=role))
            if role=="unusable":continue
            items.append((name,role,obs))
            if len(items)==32:break
    if len(items)!=32:raise RuntimeError("actual source insufficient")
    def store(rr):
        nonlocal writes
        hp=DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic
        early=DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic
        for n,role,obs in rr:
            b=obs["base"];hp.reset_ca3_sequence();hp.ca3_store_pair(b[20]["raw"],b[50]["raw"]);writes+=1
            early.reset_ca3_sequence();before=early.w_ca3.clone();early.ca3_store(b[20]["raw"])
            early.w_ca3.copy_(storkey_update(before,early._binarize(b[20]["raw"]).reshape(-1),strength=1.));writes+=1
        if hp.n_stored!=len(rr) or early.n_stored!=len(rr) or hp.w_ca3_seq.count_nonzero() or early.w_ca3_assoc.count_nonzero():raise RuntimeError("native pair/early write mismatch")
        xx=torch.stack([r[2]["base"][20]["bin"].reshape(-1) for r in rr]);yy=torch.stack([r[2]["base"][50]["bin"].reshape(-1) for r in rr]);hp.w_ca3_assoc.copy_(masked_ridge(xx,yy));hp.w_ca3.mul_(.25)
        bank=AssociativeBank(torch.stack([make_key(r[2]["base"][20],"multimodal") for r in rr]),yy)
        return hp,early,early.w_ca3.clone(),yy,bank
    def predict(hp,early,q,inh,cg,mix,mode):
        nonlocal calls
        if mode=="direct":
            p=hp.ca3_retrieve(q,cue_gain=.1).bool()[0];calls+=1;return p,(q>0)[0]
        if mode=="repeat_direct":
            p=hp.ca3_retrieve(q,cue_gain=.1);calls+=1
            p=hp.ca3_retrieve(2.*p-1.,cue_gain=.1).bool()[0];calls+=1;return p,(q>0)[0]
        p0=early.ca3_retrieve(q,cue_gain=cg);calls+=1
        actual=q*(1.-mix)+(2.*p0-1.)*mix
        p=hp.ca3_retrieve(actual,cue_gain=.1).bool()[0];calls+=1
        return p,p0.bool()[0]
    hp,early,w0,yy,bank=store(items[:12]);grid=[];best=None
    for inh,cg,mix in itertools.product((0.,.25,.5,1.),(.1,.5,1.),(0.,.25,.5,.75,1.)):
        early.w_ca3.copy_(inhibitory_matrix(w0,inh));corr=outside=missed=early_corr=0
        for n,role,obs in items[:12]:
            target=obs["base"][50]["bin"].reshape(-1)>0;early_truth=obs["base"][20]["bin"].reshape(-1)>0
            for kind,r in obs.items():
                if 20 not in r:continue
                q=r[20]["bin"].reshape(1,-1);p,e=predict(hp,early,q,inh,cg,mix,"two_stage");corr+=int(torch.equal(p,target));early_corr+=int(torch.equal(e,early_truth));outside+=int((p&~target).sum());missed+=int((target&~p).sum())
        row=dict(inhibition=inh,cue_gain=cg,mix=mix,exact=corr,outside=outside,missed=missed,early_exact=early_corr);grid.append(row);key=(corr,-outside-missed,-mix,early_corr,-inh,-cg)
        if best is None or key>best[0]:best=(key,row)
    hp,early,w0,yy,bank=store(items[12:24]);rows=[]
    for arm,inh,cg,mix in (("direct",0.,.1,0.),("repeat_direct",0.,.1,0.),("two_stage_fixed",0.,.1,1.),("two_stage_selected",best[1]["inhibition"],best[1]["cue_gain"],best[1]["mix"])):
        early.w_ca3.copy_(inhibitory_matrix(w0,inh))
        for j,(name,role,obs) in enumerate(items[12:]):
            truth=obs["base"][50]["bin"].reshape(-1)>0;early_truth=obs["base"][20]["bin"].reshape(-1)>0;nov=role=="novel" and not bool(((yy>0)==truth).all(1).any())
            for kind,r in obs.items():
                if 20 not in r:continue
                k=r[20];pred,e=predict(hp,early,k["bin"].reshape(1,-1),inh,cg,mix,"two_stage" if arm.startswith("two_stage") else arm)
                try:ref=bank.predict(make_key(k,"multimodal"),"nearest");accept=ref["accepted"] and torch.equal(pred,ref["pred"]);identity=ref["identity"]
                except ValueError:accept=False;identity=None
                rows.append(dict(seed=seed,index=name,role=role,arm=arm,view=kind,early_exact=bool(torch.equal(e,early_truth)),exact=bool(torch.equal(pred,truth)),accepted=accept,identity_correct=role=="stored" and identity==j,outside=int((pred&~truth).sum()),novel_distinct=nov,false_known=bool(nov and ((yy>0)==pred).all(1).any())))
    load_runtime_tree(owner,snap,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=sha:raise RuntimeError("owner rollback")
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_writes=writes,actual_native_retrievals=calls,grid=grid,selected=best[1],rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);prior=json.loads(a.matched_inventory.read_text());runs=[];rows=[]
    if m!=prior["asset_hashes"]:raise RuntimeError("matched manifest drift")
    for p in prior["runs"]:
        seed=p["seed"];r=run(a.assets,p["inventory"],seed);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["selected"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,matched_source=str(a.matched_inventory),repeat_source_intentional=True,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ("direct","repeat_direct","two_stage_fixed","two_stage_selected"):
        for view in ("base","dropout"):
            v=[r for r in rows if (r["arm"],r["view"])==(arm,view)];known=[r for r in v if r["role"]=="stored"];novel=[r for r in v if r["role"]=="novel"]
            metrics[f"{arm}:{view}"]=dict(known=len(known),exact=sum(r["exact"] for r in known),early_exact=sum(r["early_exact"] for r in known),accepted_exact=sum(r["accepted"] and r["exact"] and r["identity_correct"] for r in known),accepted_wrong=sum(r["accepted"] and not (r["exact"] and r["identity_correct"]) for r in known),outside=sum(r["outside"] for r in known),novel=len(novel),novel_accepted=sum(r["accepted"] for r in novel),false_known=sum(r["false_known"] for r in novel))
    s=dict(metrics=metrics,selected=[r["selected"] for r in runs],counts={k:sum(r[k] for r in runs) for k in ("actual_native_ticks","actual_native_writes","actual_native_retrievals")},release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
