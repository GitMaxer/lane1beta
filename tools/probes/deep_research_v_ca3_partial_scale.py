#!/usr/bin/env python3
"""V190 actual public CA3 assembly completion at reduced scale and DG sparsity."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from tools.probes.deep_research_v_ca3_native_veto import capture
from ziwago.research.nmnist_events import DIM,event_bins
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.storkey_ca3 import storkey_update
WIDTHS=(16,32,64,128);DENSITIES=(.02,.08);ARMS=("native","storkey","zero");VIEWS=("full","half_signed","half_positive")
@torch.no_grad()
def run(path,ex,hashes,seed):
    cfg={(n,d):HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=n,dg_sparsity=d) for n in WIDTHS for d in DENSITIES}
    source={k:DualHippocampus(c,input_dim=DIM,seed=seed) for k,c in cfg.items()}
    for o in source.values():o.laplace.reset_state()
    snap={k:export_runtime_tree(o) for k,o in source.items()};dig={k:data_sha256(v) for k,v in snap.items()}
    receivers={k:{a:DualHippocampus(c,input_dim=DIM,seed=seed).episodic for a in ARMS} for k,c in cfg.items()}
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed+7);inv=[];items=[];ticks=0
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);stream=normalize_stream(x,"channel_fast");obs={k:capture(source[k],snap[k],dig[k],stream) for k in cfg};ticks+=len(x)*len(cfg)
            if not all(50 in o for o in obs.values()):
                inv.append(dict(index=name,split="Train",sha256=h,events=rc["events"],role="unusable"));continue
            target=len(items) if len(items)<12 else None
            if target is not None:
                for k,r in receivers.items():
                    rawca3=obs[k][50]["raw"];xi=obs[k][50]["bin"].reshape(-1)
                    for a,hp in r.items():
                        before=hp.w_ca3.clone();count=hp.n_stored;hp.reset_ca3_sequence();hp.ca3_store(rawca3)
                        if hp.n_stored!=count+1 or hp.w_ca3_assoc.count_nonzero() or hp.w_ca3_seq.count_nonzero():raise RuntimeError("native auto write mismatch")
                        decay=hp.capacity/(hp.capacity+1.) if count>=hp.capacity else 1.
                        if a=="storkey":hp.w_ca3.copy_(storkey_update(before,xi,decay=decay,strength=1.))
                        if a=="zero":hp.w_ca3.zero_()
                        if a=="native" and not torch.equal(hp.w_ca3,storkey_update(before,xi,decay=decay,strength=0.)):raise RuntimeError("native Hebb mismatch")
            inv.append(dict(index=name,split="Train",sha256=h,events=rc["events"],identity=target,role="stored" if target is not None else "novel",anchors={f"{k[0]}:{k[1]}":data_sha256(v[50]["bin"]) for k,v in obs.items()}))
            items.append((name,target,obs))
            if len(items)==20:break
    if len(items)!=20:raise RuntimeError("insufficient actual source")
    rows=[];details={};calls=steps=0
    for (n,d),r in receivers.items():
        key=(n,d);load_runtime_tree(source[key],snap[key],_reuse_current_tensors=True,_remove_missing_attributes=True)
        if data_sha256(export_runtime_tree(source[key]))!=dig[key]:raise RuntimeError("native source rollback")
        vals=torch.stack([obs[key][50]["bin"].reshape(-1) for _,_,obs in items]);known=vals[:12]>0
        details[f"{n}:{d}"]=dict(unique=len(torch.unique(vals[:12],dim=0)),active_mean=float(known.float().mean()),mean_offdiag_cos=float(((vals[:12]@vals[:12].T)/n)[~torch.eye(12,dtype=torch.bool)].mean()),capacity=r["native"].capacity,weight_bytes=r["native"].w_ca3.numel()*4)
        for i,(name,target,obs) in enumerate(items):
            xi=vals[i];truth=xi>0;positive=torch.where(truth)[0];keep=positive[torch.randperm(len(positive),generator=g)[:max(1,len(positive)//2)]]
            p=torch.zeros(n);p[keep]=1.;s=xi.clone();s[torch.randperm(n,generator=g)[:n//2]]=0.;novel_distinct=target is None and not bool((known==truth).all(1).any())
            for view,q in (("full",xi),("half_signed",s),("half_positive",p)):
                for arm,hp in r.items():
                    before=hp.w_ca3.clone();pred=hp.ca3_retrieve(q[None]).bool()[0];calls+=1;steps+=hp.ca3_metrics()["n_steps"]
                    if not torch.equal(before,hp.w_ca3):raise RuntimeError("read changed native weights")
                    rows.append(dict(seed=seed,width=n,dg_sparsity=d,index=name,target=target,view=view,arm=arm,exact=bool(torch.equal(pred,truth)),bit=float((pred==truth).float().mean()),missed_positive=int((truth&~pred).sum()),outside_positive=int((pred&~truth).sum()),positive_count=int(truth.sum()),novel_distinct=novel_distinct,false_known=bool(novel_distinct and (known==pred).all(1).any()),cue_nonzero=int(q.count_nonzero()),native_steps=hp.ca3_metrics()["n_steps"]))
    return dict(seed=seed,inventory=inv,actual_source_ticks=ticks,actual_native_writes=sum(h.n_stored for r in receivers.values() for h in r.values()),actual_native_retrievals=calls,actual_native_recurrent_iterations=steps,details=details,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3433,3449):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_source_ticks"],r["actual_native_retrievals"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for n in WIDTHS:
        for density in DENSITIES:
            for a in ARMS:
                for v in VIEWS:
                    rr=[r for r in rows if (r["width"],r["dg_sparsity"],r["arm"],r["view"])==(n,density,a,v)];known=[r for r in rr if r["target"] is not None];novel=[r for r in rr if r["novel_distinct"]]
                    metrics[f"{n}:{density}:{a}:{v}"]=dict(known=len(known),exact=sum(r["exact"] for r in known),mean_bit=sum(r["bit"] for r in known)/len(known),missed_positive=sum(r["missed_positive"] for r in known),outside_positive=sum(r["outside_positive"] for r in known),novel_distinct=len(novel),false_known=sum(r["false_known"] for r in novel))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_source_ticks","actual_native_writes","actual_native_retrievals","actual_native_recurrent_iterations")},release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s["counts"])
if __name__=="__main__":main()
