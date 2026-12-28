#!/usr/bin/env python3
"""Actual native spike-feature FD covariance repair; streaming old/new control."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_latent_stats_revision as vis
from tools.probes import deep_research_v_shd_latent_stats_revision as aud
from tools.probes.deep_research_v_temporal_class_exit import acquire,features
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.diagonal_restored_ridge import DiagonalRestoredRidge
RANKS=(4,8,16,32,64)
MODES=("restored","truncated","diagonal")
def fit(x,y,rank):
    m=DiagonalRestoredRidge(x.shape[1],y.shape[1],rank)
    for a,b in zip(x,y,strict=True):m.observe(a,b)
    return m
def metrics(p,t,ref):
    return dict(correct=int((p.argmax(1)==t).sum()),n=len(t),agreement=int((p.argmax(1)==ref.argmax(1)).sum()),max_logit_error=float((p-ref).abs().max()),rms_logit_error=float((p-ref).square().mean().sqrt()))
def run(path,prior,seed,acoustic,frozen=None):
    g=torch.Generator().manual_seed(seed);dim=(aud if acoustic else vis).DIM;e=torch.eye(dim);w=torch.cat((e,(e+e[torch.randperm(dim,generator=g)])*.5));data={};ticks=0;spikes=0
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
                    if cropped or data_sha256(x)!=r["input_sha256"]:raise RuntimeError("source drift")
                else:
                    raw=f.read(idx);x,rc=vis.event_bins(raw)
                    if hashlib.sha256(raw).hexdigest()!=r["sha256"] or rc["cropped"]:raise RuntimeError("source drift")
                s,_=acquire(x,seed,w);ticks+=len(s);spikes+=int(s.sum())
                if data_sha256(s)!=r["native_raster_sha256"]:raise RuntimeError("native raster drift")
                rr.append((idx,r["label"],torch.cat((features(s),torch.ones(1))).double()))
        data[split.lower()]=rr
    tr=data["train"];te=data["test"];labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);c=20 if acoustic else 10
    x=torch.stack([r[2] for r in tr]);tx=torch.stack([r[2] for r in te]);y=torch.nn.functional.one_hot(labels,c).double()
    eye=torch.eye(x.shape[1],dtype=torch.float64)
    def exact(ix):return torch.linalg.solve(x[ix].T@x[ix]+.1*eye,x[ix].T@y[ix])
    val=torch.cat([(labels==i).nonzero().flatten()[:1] for i in labels.unique().tolist()]);dev=torch.tensor([i for i in range(len(tr)) if i not in set(val.tolist())])
    ref=x[val]@exact(dev);grid=[]
    for rank in RANKS:
        m=fit(x[dev],y[dev],rank)
        for mode in MODES:
            z=metrics(x[val]@m.solve(mode),labels[val],ref);grid.append(dict(rank=rank,mode=mode,**z))
    # Rank per mode is frozen on first owner's training-only validation. No test tuning.
    if frozen is None:
        frozen={mode:max((r for r in grid if r["mode"]==mode),key=lambda r:(r["correct"],r["agreement"],-r["rms_logit_error"],-r["rank"]))["rank"] for mode in MODES}
    old=(labels<c//2).nonzero().flatten();new=(labels>=c//2).nonzero().flatten();joint=torch.cat((old,new))
    removed=old[::3];remaining=torch.tensor([int(i) for i in joint if int(i) not in set(removed.tolist())])
    records=[]
    for mode,rank in frozen.items():
        m=fit(x[old],y[old],rank)
        def record(stage,ix,s):
            w=m.solve(mode);p=tx@w;ref=tx@exact(ix)
            approx=(torch.diag(m.diagonal) if mode=="diagonal" else m.b.T@m.b+(torch.diag(m.residual()) if mode=="restored" else 0))
            gram=x[ix].T@x[ix]
            records.append(dict(mode=mode,rank=rank,stage=stage,state=m.report(),max_diagonal_error=float((approx.diag()-gram.diag()).abs().max()),relative_gram_error=float((approx-gram).norm()/gram.norm()),groups={name:metrics(p[mask],tl[mask],ref[mask]) for name,mask in (("old",tl<c//2),("new",tl>=c//2))},exact_correct=int((ref.argmax(1)==tl).sum()),operation=s))
        record("old",old,"stream")
        for i in new:m.observe(x[i],y[i])
        record("joint",joint,"continued_append")
        m=fit(x[remaining],y[remaining],rank)
        record("retracted",remaining,"original_row_rebuild_not_sketch_delete")
    return dict(seed=seed,actual_native_ticks=ticks,actual_native_spikes=spikes,policy=frozen,validation_rows=len(val),validation_grid=grid,records=records,removed=len(removed),release_permitted=False)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");a=q.parse_args()
    torch.set_num_threads(1);prior=json.loads(a.matched_inventory.read_text());m=(aud if a.acoustic else vis).manifest(a.assets)
    if m!=prior["asset_hashes"]:raise RuntimeError("asset drift")
    runs=[];frozen=None
    for r in prior["runs"]:
        out=run(a.assets,r,r["seed"],a.acoustic,frozen);frozen=out["policy"];runs.append(out);print(out["seed"],frozen,[(v["mode"],v["stage"],sum(z["correct"] for z in v["groups"].values()),v["exact_correct"]) for v in out["records"]],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"summary.json").write_text(json.dumps(dict(asset_hashes=m,matched_inventory=str(a.matched_inventory),runs=runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
