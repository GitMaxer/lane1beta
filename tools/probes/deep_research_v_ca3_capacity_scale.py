#!/usr/bin/env python3
"""V115 paired actual N-MNIST observations across native CA3 population sizes."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_multimodal_future_assoc import capture,DIM,HippocampusCfg,DualHippocampus,export_runtime_tree,load_runtime_tree,data_sha256
from ziwago.research.nmnist_events import event_bins
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.ca3_masked_assoc import masked_ridge
WIDTHS=(16,32,64,128);KINDS=("base","fluctuation","dropout")
@torch.no_grad()
def run(path,ex,hashes,seed):
    cfg={n:HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=n) for n in WIDTHS}
    own={n:DualHippocampus(c,input_dim=DIM,seed=seed) for n,c in cfg.items()}
    for o in own.values():o.laplace.reset_state()
    snap={n:export_runtime_tree(o) for n,o in own.items()};dig={n:data_sha256(s) for n,s in snap.items()}
    recv={n:DualHippocampus(c,input_dim=DIM,seed=seed).episodic for n,c in cfg.items()}
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed+7);items=[];inventory=[];rows=[];ticks=0;calls=0
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rec=event_bins(raw)
            row=dict(index=name,sha256=h,events=rec["events"],label=int(name.split("/")[1]))
            if h in hashes or rec["cropped"]:row["role"]="excluded";inventory.append(row);continue
            hashes.add(h);fluct=1.+.1*torch.where(torch.rand(x.shape,generator=g)>.5,1.,-1.);drop=torch.randperm(DIM,generator=g)[:2];d=x.clone();d[:,drop]=0.
            views={k:normalize_stream(v,"channel_fast") for k,v in dict(base=x,fluctuation=x*fluct,dropout=d).items()}
            obs={n:{k:capture(own[n],snap[n],dig[n],v) for k,v in views.items()} for n in WIDTHS};ticks+=sum(len(v) for v in views.values())*len(WIDTHS)
            if not all(t in obs[n]["base"] for n in WIDTHS for t in (20,50)):
                row["role"]="base_anchor_refused";inventory.append(row);continue
            target=len(items) if len(items)<24 else None
            if target is not None:
                for n,hp in recv.items():
                    a=obs[n]["base"];count=hp.n_stored;hp.reset_ca3_sequence();hp.ca3_store_pair(a[20]["raw"],a[50]["raw"])
                    if hp.n_stored!=count+1 or hp.w_ca3_seq.count_nonzero():raise RuntimeError("native pair receipt failure")
            row.update(role="stored" if target is not None else "unstored",identity=target,anchor_hashes={n:{t:data_sha256(obs[n]["base"][t]["bin"]) for t in (20,50)} for n in WIDTHS});inventory.append(row);items.append((name,target,obs))
            if len(items)==36:break
    if len(items)!=36:raise RuntimeError("insufficient paired observations")
    details={}
    for n,hp in recv.items():
        load_runtime_tree(own[n],snap[n],_reuse_current_tensors=True,_remove_missing_attributes=True)
        if data_sha256(export_runtime_tree(own[n]))!=dig[n]:raise RuntimeError("source rollback failure")
        old=hp.w_ca3_assoc.clone();auto=hp.w_ca3.clone();y=torch.stack([r[n]["base"][50]["bin"].reshape(-1) for _,_,r in items[:24]]);x=torch.stack([r[n]["base"][20]["bin"].reshape(-1) for _,_,r in items[:24]])
        proposal=masked_ridge(x,y);details[n]=dict(unique_keys=len(torch.unique(x,dim=0)),unique_targets=len(torch.unique(y,dim=0)),matrix_bytes=hp.w_ca3.numel()*hp.w_ca3.element_size()+hp.w_ca3_assoc.numel()*hp.w_ca3_assoc.element_size()+hp.w_ca3_seq.numel()*hp.w_ca3_seq.element_size(),dense_elements_per_step=2*n*n,assoc_elements_per_query=n*n)
        for arm,w,a in (("native",old,auto),("masked_quarter",proposal,.25*auto)):
            hp.w_ca3_assoc.copy_(w);hp.w_ca3.copy_(a)
            for name,target,obs in items:
                expected=obs[n]["base"][50]["bin"].reshape(-1)>0;distinct=not bool((y>0).eq(expected).all(-1).any())
                for k,r in obs[n].items():
                    if 20 not in r:rows.append(dict(seed=seed,width=n,index=name,target=target,kind=k,arm=arm,available=False,exact=False,bit=0.,novel_distinct=target is None and distinct,false_known=False));continue
                    p=hp.ca3_retrieve(r[20]["bin"].reshape(1,-1)).bool()[0];calls+=1
                    rows.append(dict(seed=seed,width=n,index=name,target=target,kind=k,arm=arm,available=True,exact=bool(torch.equal(p,expected)),bit=float((p==expected).float().mean()),novel_distinct=target is None and distinct,false_known=bool(target is None and distinct and (y>0).eq(p).all(-1).any())))
        hp.w_ca3_assoc.copy_(old);hp.w_ca3.copy_(auto)
    return dict(seed=seed,inventory=inventory,actual_source_ticks=ticks,actual_native_writes=sum(r.n_stored for r in recv.values()),actual_native_retrievals=calls,width_details=details,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex=set();hashes=set();prior=[]
    for p in sorted(a.prior_dir.glob("*/*.json")):
        if p.name not in ("raw.json","inventory.json") or p.parent==a.output_dir:continue
        z=json.loads(p.read_text());assets=z.get("asset_hashes") if isinstance(z,dict) else None
        if assets==m:
            rr=z["inventory"]+z.get("exclusions",[]);rr=[r for r in rr if r.get("split","Train")=="Train"]
        elif isinstance(assets,dict) and assets.get("vision")==m:rr=[r for r in z["inventory"] if r["modality"]=="vision"]
        elif isinstance(assets,dict) and assets.get("nmnist")==m:rr=[r for r in z["rows"] if r["source"]=="nmnist_train"]
        else:continue
        for r in rr:
            ex.add(r.get("name",r.get("index")));hashes.add(r.get("sha256",r.get("recording_sha256")))
        prior.append(str(p))
    if len(prior)<12:raise RuntimeError("incomplete prior inventories")
    runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2243,2251):
        r=run(a.assets,ex,hashes,seed);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_source_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for n in WIDTHS:
        for arm in ("native","masked_quarter"):
            for kind in KINDS:
                v=[r for r in rows if (r["width"],r["arm"],r["kind"])==(n,arm,kind)];known=[r for r in v if r["target"] is not None];novel=[r for r in v if r["target"] is None]
                metrics[f"{n}:{arm}:{kind}"]=dict(stored=len(known),exact=sum(r["exact"] for r in known),missing=sum(not r["available"] for r in known),mean_bit=sum(r["bit"] for r in known)/len(known),novel_distinct=sum(r["novel_distinct"] for r in novel),false_known=sum(r["false_known"] for r in novel))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_source_ticks","actual_native_writes","actual_native_retrievals")},release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
