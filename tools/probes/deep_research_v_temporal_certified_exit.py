#!/usr/bin/env python3
"""Actual causal binary spike completion bound for frozen full-horizon readout."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_latent_stats_revision as vis
from tools.probes import deep_research_v_shd_latent_stats_revision as aud
from tools.probes.deep_research_v_temporal_class_exit import acquire,features
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.research.temporal_completion_certificate import certify
from ziwago.organism.trainer_handoff import data_sha256
def run(path,prior,seed,acoustic):
    g=torch.Generator().manual_seed(seed);dim=(aud if acoustic else vis).DIM;e=torch.eye(dim);w=torch.cat((e,(e+e[torch.randperm(dim,generator=g)])*.5));data={};ticks=0
    if acoustic:
        import h5py
        files=(("train",h5py.File(path/"shd_train.h5","r")),("test",h5py.File(path/"shd_test.h5","r")))
    else:files=(("Train",zipfile.ZipFile(path/"Train.zip")),("Test",zipfile.ZipFile(path/"Test.zip")))
    for split,f in files:
        rr=[]
        with f:
            for r in prior["inventory"]:
                if r["split"]!=split or r.get("role")=="excluded_cropped":continue
                idx=r["index"]
                if acoustic:
                    x,total,cropped=aud.event_bins(f["spikes/times"][idx],f["spikes/units"][idx])
                    if cropped or data_sha256(x)!=r["input_sha256"]:raise RuntimeError("actual source drift")
                else:
                    raw=f.read(idx);x,rc=vis.event_bins(raw)
                    if hashlib.sha256(raw).hexdigest()!=r["sha256"] or rc["cropped"]:raise RuntimeError("actual source drift")
                s,_=acquire(x,seed,w);ticks+=len(s)
                if data_sha256(s)!=r["native_raster_sha256"]:raise RuntimeError("native source raster drift")
                rr.append((idx,r["label"],x,s))
        data[split.lower()]=rr
    tr=data["train"];te=data["test"];labels=torch.tensor([r[1] for r in tr]);nclass=20 if acoustic else 10;y=torch.nn.functional.one_hot(labels,nclass).float()
    # Same complete training-only feature fit as exact baseline V249/250.
    model=fit(torch.stack([features(r[3]) for r in tr]),y);rows=[];online_ticks=0
    for idx,label,x,s in te:
        f=features(s);full=int(scores(f[None],model).argmax());T=len(s);bounds=[T*i//4 for i in (1,2,3,4)]
        h=[certify(s[:b],T,model) for b in bounds]
        if any(r["certified"] and r["winner"]!=full for r in h):raise RuntimeError("false completion certificate")
        stop=next((i for i,r in enumerate(h[:-1]) if r["certified"]),3)
        online,obs=acquire(x,seed,w,certificate=lambda p:certify(p,T,model));online_ticks+=len(online)
        if len(online)!=bounds[stop] or not torch.equal(online,s[:len(online)]) or obs!=h[:stop+1]:raise RuntimeError("native certified stopping mismatch")
        if stop<3:pred=obs[-1]["winner"]
        else:pred=int(scores(features(online)[None],model).argmax())
        if pred!=full:raise RuntimeError("changed actual raw winner")
        rows.append(dict(index=idx,label=label,winner=pred,full_ticks=T,actual_ticks=len(online),stop=stop,certificates=h))
    return dict(seed=seed,actual_full_native_ticks=ticks,actual_online_native_ticks=online_ticks,metrics=dict(n=len(rows),correct=sum(r["winner"]==r["label"] for r in rows),early=sum(r["stop"]<3 for r in rows),certified_full=sum(r["certificates"][-1]["certified"] for r in rows),full_ticks=sum(r["full_ticks"] for r in rows),saved_ticks=sum(r["full_ticks"]-r["actual_ticks"] for r in rows)),rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");a=q.parse_args()
    torch.set_num_threads(1);prior=json.loads(a.matched_inventory.read_text());m=(aud if a.acoustic else vis).manifest(a.assets)
    if m!=prior["asset_hashes"]:raise RuntimeError("manifest drift")
    runs=[]
    for r in prior["runs"]:
        out=run(a.assets,r,r["seed"],a.acoustic);runs.append(out);print(out["seed"],out["metrics"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(dict(runs=runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(dict(runs=[{k:v for k,v in r.items() if k!="rows"} for r in runs],release_permitted=False),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
