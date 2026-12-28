#!/usr/bin/env python3
"""V39 speaker-disjoint SHD public event-data pilot on actual native EC clocks.

Only official HDF5 spike times, unit IDs, labels and anonymous speaker split
IDs are read. No audio reconstruction, pretrained model, private dataset,
whole-organism language or standard benchmark accuracy claim.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.temporal_order_bank import TemporalOrderBank,fit_readout,predict_readout

DIM=32;BINS=120;BIN_SECONDS=.01
ARMS=("native_laplace","antisymmetric","bag","time_histogram")
MD5={"train":"d47c9825dee33347913e8ce0f2be08b0","test":"3062a80ec0c5719404d5b02e166543b1"}
HDF5_SHA256={"train":"2bddb4bd46732f09982b7d1631b7c29c19853c73d3d240e3eb32bba909bdd6c1",
             "test":"47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3"}


def file_digest(path,algorithm):
    h=hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def manifest(path):
    result={}
    for split in ("train","test"):
        gz=path/f"shd_{split}.h5.gz";f=path/f"shd_{split}.h5"
        if file_digest(gz,"md5")!=MD5[split]:raise ValueError("official SHD public archive hash mismatch")
        digest=file_digest(f,"sha256")
        if digest!=HDF5_SHA256[split]:raise ValueError("decompressed public HDF5 digest mismatch")
        result[split]={"official_archive_md5":MD5[split],"hdf5_sha256":digest}
    return result


def event_bins(times,units):
    times=np.asarray(times);units=np.asarray(units)
    if times.shape!=units.shape or times.ndim!=1 or not np.isfinite(times).all() or (times<0).any() or (units<0).any() or (units>=700).any():
        raise ValueError("invalid SHD event arrays")
    t=np.floor(times/BIN_SECONDS).astype(np.int64)
    channel=(units.astype(np.int64)*DIM)//700
    keep=t<BINS;counts=np.zeros((BINS,DIM),dtype=np.int64)
    np.add.at(counts,(t[keep],channel[keep]),1)
    if counts.sum()!=keep.sum():raise RuntimeError("event mass lost")
    # Fixed scalar log encoding. No learned statistics or test labels.
    return torch.from_numpy(np.log1p(counts).astype(np.float32)/4.),int(len(times)),int((~keep).sum())


def split_indices(labels,speakers,allowed,per_class,seed,exclude=()):
    rng=np.random.default_rng(seed);selected=[];ex=set(exclude)
    for label in range(20):
        buckets={int(s):[i for i in rng.permutation(np.flatnonzero((labels==label)&(speakers==s))) if int(i) not in ex] for s in sorted(allowed)}
        group=[]
        while len(group)<per_class:
            changed=False
            for s in sorted(buckets,key=lambda s:(len([i for i in group if speakers[i]==s]),s)):
                if buckets[s] and len(group)<per_class:group.append(int(buckets[s].pop()));changed=True
            if not changed:raise ValueError("insufficient public speaker-disjoint samples")
        selected.extend(group)
    return tuple(selected)


@torch.no_grad()
def extract(path,seed,train_per,test_per,*,split_seed=20261228,exclude=None):
    import h5py
    owner=DualHippocampus(HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64),input_dim=DIM,seed=seed)
    owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot);alphas=owner.laplace.alphas.clone()
    features={arm:[] for arm in ARMS};rows=[];ticks=0
    with h5py.File(path/"shd_train.h5","r") as train,h5py.File(path/"shd_test.h5","r") as test:
        tr_s=train["extra/speaker"][:];te_s=test["extra/speaker"][:];tr_l=train["labels"][:];te_l=test["labels"][:]
        train_speakers=set(map(int,tr_s));unseen=set(map(int,te_s))-train_speakers
        if not unseen or train_speakers&unseen:raise RuntimeError("missing unseen official test speakers")
        # fixed sample split independent of receiver seed
        exclude=exclude or {"train":(),"test":()}
        ti=split_indices(tr_l,tr_s,train_speakers,train_per,split_seed,exclude["train"])
        vi=split_indices(te_l,te_s,unseen,test_per,split_seed+1,exclude["test"])
        if set(ti)&set(exclude["train"]) or set(vi)&set(exclude["test"]):raise RuntimeError("previous subset leakage")
        for split,file,indices,labs,speakers in (("train",train,ti,tr_l,tr_s),("test",test,vi,te_l,te_s)):
            for idx in indices:
                stream,total,cropped=event_bins(file["spikes/times"][idx],file["spikes/units"][idx])
                if load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True) is not owner or data_sha256(export_runtime_tree(owner))!=base:
                    raise RuntimeError("native sample owner restore mismatch")
                anti=TemporalOrderBank(DIM,alphas);hist=torch.zeros(8,DIM)
                for k,x in enumerate(stream):
                    clock=owner.tick_n;subclock=owner.episodic.tick_n;old=owner.laplace.state.clone()
                    out=owner.tick(x,ach=.5,adenosine=.1,learn=False,token_event=bool(x.norm()))
                    if owner.tick_n!=clock+1 or owner.episodic.tick_n!=subclock+1 or not torch.equal(out.laplace_state,alphas*old+x[None,None,:]):
                        raise RuntimeError("native per-bin temporal clock or recurrence mismatch")
                    anti.step(x[None]);hist[min(7,k*8//BINS)]+=x;ticks+=1
                states={"native_laplace":owner.laplace.state,"antisymmetric":anti.state,"bag":stream.sum(0).repeat(8,1),"time_histogram":hist}
                for key,state in states.items():features[key].append(state.detach().clone().flatten())
                rows.append(dict(index=idx,split=split,label=int(labs[idx]),speaker=int(speakers[idx]),events=total,cropped=cropped,
                                 nonempty_bins=int((stream.norm(dim=1)>0).sum()),input_sha256=data_sha256(stream)))
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("native final rollback mismatch")
    tr=[i for i,r in enumerate(rows) if r["split"]=="train"];te=[i for i,r in enumerate(rows) if r["split"]=="test"]
    if {rows[i]["speaker"] for i in tr}&{rows[i]["speaker"] for i in te}:raise RuntimeError("speaker leakage")
    y=torch.nn.functional.one_hot(torch.tensor([r["label"] for r in rows]),20).float()
    # train speaker-folds only; no official test data in hyperparameters.
    groups=sorted({rows[i]["speaker"] for i in tr});fold={s:k%3 for k,s in enumerate(groups)}
    results=[];calibration={}
    for arm in ARMS:
        x=torch.stack(features[arm]);candidates=[]
        for reg in (.01,.1,1.,10.,100.):
            for normalize in (False,True):
                correct=0;n=0
                for f in range(3):
                    a=[i for i in tr if fold[rows[i]["speaker"]]!=f];b=[i for i in tr if fold[rows[i]["speaker"]]==f]
                    if not a or not b:raise RuntimeError("empty calibration speaker fold")
                    pred=predict_readout(fit_readout(x[a],y[a],ridge=reg,normalize=normalize),x[b]).argmax(1)
                    correct+=int((pred==y[b].argmax(1)).sum());n+=len(b)
                candidates.append(dict(ridge=reg,normalize=normalize,cv_correct=correct,cv_n=n))
        best=max(candidates,key=lambda v:(v["cv_correct"],v["ridge"],not v["normalize"]))
        calibration[arm]=dict(selected=best,grid=candidates)
        fit=fit_readout(x[tr],y[tr],ridge=best["ridge"],normalize=best["normalize"])
        pred=predict_readout(fit,x[te]).argmax(1)
        for i,k in zip(te,pred.tolist(),strict=True):
            results.append(rows[i]|dict(arm=arm,prediction=k,correct=k==rows[i]["label"],state_sha256=data_sha256(x[i])))
    return dict(seed=seed,split_seed=split_seed,native_local_ticks=ticks,train_rows=len(tr),test_rows=len(te),train_speaker_count=len({rows[i]["speaker"] for i in tr}),
                test_speaker_count=len({rows[i]["speaker"] for i in te}),captured_events=sum(r["events"] for r in rows),
                cropped_events=sum(r["cropped"] for r in rows),nonempty_bins=sum(r["nonempty_bins"] for r in rows),
                bins=BINS,bin_seconds=BIN_SECONDS,feature_dim=DIM,model_dynamic_bytes=8*DIM*4,
                calibration=calibration,inventory=rows,results=results,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--seed",type=int,default=997);p.add_argument("--train-per-class",type=int,default=6)
    p.add_argument("--test-per-class",type=int,default=3);p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--split-seed",type=int,default=20261228);p.add_argument("--exclude-raw",type=Path);a=p.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    exclude=None
    if a.exclude_raw is not None:
        prior=json.loads(a.exclude_raw.read_text())
        if prior["asset_hashes"]!=m:raise ValueError("exclude set from other dataset")
        exclude={s:tuple(x["index"] for x in prior["inventory"] if x["split"]==s) for s in ("train","test")}
    r=extract(a.assets,a.seed,a.train_per_class,a.test_per_class,split_seed=a.split_seed,exclude=exclude)
    (d/"raw.json").write_text(json.dumps(dict(asset_hashes=m,**r),indent=2,allow_nan=False)+"\n")
    summary={key:r[key] for key in ("seed","native_local_ticks","train_rows","test_rows","train_speaker_count","test_speaker_count","captured_events","cropped_events","nonempty_bins")}
    summary["metrics"]={a:dict(n=sum(x["arm"]==a for x in r["results"]),correct=sum(x["arm"]==a and x["correct"] for x in r["results"])) for a in ARMS}
    (d/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(summary)
if __name__=="__main__":main()
