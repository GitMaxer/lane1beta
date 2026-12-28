#!/usr/bin/env python3
"""Actual native task-aligned slow soma feedback, shuffled-label and readout-only controls."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_latent_stats_revision as vis
from tools.probes import deep_research_v_shd_latent_stats_revision as aud
from tools.probes.deep_research_v_temporal_class_exit import features
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.native_slow_predictor import SlowPredictorState
from ziwago.research.task_aligned_slow_current import TaskAlignedSlowCurrent
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def extract(x,seed,w,mode,gain,model=None):
    syn=GenesisSynapse(x.shape[1],64,USSynapseCfg(density=.1),seed=seed);syn.mask.copy_(w>0);syn._invalidate_mask_cache();syn.w_slow.copy_(2.*w);syn.w_fast.zero_();syn.externally_clocked=True;syn.learning_enabled=False;syn.glutamine_rate=16.
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64);events=[];current_sq=0.;peak=0.;silent_injection=0
    m=SlowPredictorState(x.shape[1],rank=4,order=4,window=len(x)/2,seed=seed+13);hist=[];drives=[]
    for v in x:
        z=m.before();drive=syn.drive(v[None]);hist.append(z);drives.append(drive[0].clone());cur=None if model is None else model.current(z,gain)[None,:] 
        if cur is not None:
            current_sq+=float(cur.square().sum());peak=max(peak,float(cur.abs().max()));silent_injection+=int(not bool(v.any()) and bool(cur.any()))
        out=pool.step(drive,zero,zero,i_ext=cur,capture_refractory_dwell=True);r=out.refractory_dwell_summary
        if not r["valid"] or r["emitted_supra_count"]!=int(out.s.sum()) or not bool(((out.s==0)|(out.s==1)).all()):raise RuntimeError("actual native comparator receipt")
        events.append(out.s[0].clone());syn.advance_time(1.,s_pre=v.clamp(0,.35),s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=True);m.observe(v)
    s=torch.stack(events);return features(s),dict(raster=data_sha256(s),spikes=int(s.sum()),ticks=len(s),current_sq=current_sq,peak=peak,silent_injection=silent_injection,memory=m.memory.report()|{"input_projection_bytes":m.projection.numel()*4,"model":model.report() if model else None},hist=torch.stack(hist),drives=torch.stack(drives),native_rate=s.mean(0))
@torch.no_grad()
def run(path,prior,seed,acoustic,frozen=None):
    g=torch.Generator().manual_seed(seed);dim=(aud if acoustic else vis).DIM;e=torch.eye(dim);w=torch.cat((e,(e+e[torch.randperm(dim,generator=g)])*.5));data={}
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
                rr.append((idx,r["label"],x,r["native_raster_sha256"]))
        data[split.lower()]=rr
    tr=data["train"];te=data["test"];labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);c=20 if acoustic else 10;y=torch.nn.functional.one_hot(labels,c).float()
    val=torch.cat([(labels==i).nonzero().flatten()[:1] for i in labels.unique().tolist()]);dev=torch.tensor([i for i in range(len(tr)) if i not in set(val.tolist())])
    calls=ticks=0;cache={};grid=[];models={}
    def collect(rr,mode,gain):
        nonlocal calls,ticks
        xs=[];rs=[]
        for idx,l,x,sha in rr:
            z,r=extract(x,seed,w,mode,gain,models.get(mode));calls+=1;ticks+=r["ticks"]
            if mode=="native" and r["raster"]!=sha:raise RuntimeError("actual native baseline raster drift")
            xs.append(z);rs.append(r)
        return torch.stack(xs),rs
    base,base_rows=collect(tr,"native",0.);cache[("native",0.)]=(base,base_rows)
    sx=torch.stack([base_rows[i]["hist"].mean(0) for i in dev]);sy=torch.stack([base_rows[i]["native_rate"] for i in dev])
    gen=torch.Generator().manual_seed(seed+600)
    models["task"]=TaskAlignedSlowCurrent(sx,sy,labels[dev],c)
    models["shuffled_label"]=TaskAlignedSlowCurrent(sx,sy,labels[dev][torch.randperm(len(dev),generator=gen)],c)
    prediction={"source_training_recordings":len(sx),"memory_dimension":sx.shape[1]}
    if frozen is None:
        frozen={"native":0.,"readout_only":0.}
        for mode in ("task","shuffled_label"):
            candidates=[]
            for gain in (.5,2.,6.):
                x,rs=collect(tr,mode,gain);cache[(mode,gain)]=(x,rs)
                p=scores(x[val],fit(x[dev],y[dev]));correct=int((p.argmax(1)==labels[val]).sum());mse=float((p-y[val]).square().mean())
                z=dict(mode=mode,gain=gain,correct=correct,mse=mse,spikes=sum(r["spikes"] for r in rs));grid.append(z);candidates.append(z)
            frozen[mode]=min(candidates,key=lambda r:(-r["correct"],r["mse"],r["gain"]))["gain"]
    records=[]
    for mode,gain in frozen.items():
        x,rs=cache[(mode,gain)] if (mode,gain) in cache else (base,base_rows) if mode=="readout_only" else collect(tr,mode,gain)
        t=time.perf_counter_ns();tx,ts=collect(te,mode,gain);elapsed=time.perf_counter_ns()-t
        if mode=="readout_only":
            x=torch.cat((x,torch.stack([r["hist"].mean(0) for r in rs])),1)
            tx=torch.cat((tx,torch.stack([r["hist"].mean(0) for r in ts])),1)
            if any(r["raster"]!=z[3] for r,z in zip(ts,te,strict=True)):raise RuntimeError("readout-only baseline drift")
        p=scores(tx,fit(x,y));pred=p.argmax(1);rec=dict(mode=mode,gain=gain,correct=int((pred==tl).sum()),n=len(te),mse=float((p-torch.nn.functional.one_hot(tl,c)).square().mean()),spikes=sum(r["spikes"] for r in ts),physical_ticks=sum(r["ticks"] for r in ts),silent_injection=sum(r["silent_injection"] for r in ts),current_rms=(sum(r["current_sq"] for r in ts)/(64*sum(r["ticks"] for r in ts)))**.5,peak=max(r["peak"] for r in ts),elapsed_ns=elapsed,memory=ts[0]["memory"],rows=[dict(index=q[0],label=q[1],prediction=int(a),native_raster_sha256=r["raster"]) for q,a,r in zip(te,pred,ts,strict=True)])
        records.append(rec);print(seed,mode,gain,rec["correct"],rec["spikes"],flush=True)
    return dict(seed=seed,frozen=frozen,source_validation_count=len(val),source_fit=prediction,source_observed_recordings=len(sx),validation_grid=grid,actual_native_runs=calls,actual_native_ticks=ticks,records=records,release_permitted=False)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");q.add_argument("--fresh-inventory",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);prior=json.loads(a.matched_inventory.read_text());m=(aud if a.acoustic else vis).manifest(a.assets)
    if m!=prior["asset_hashes"]:raise RuntimeError("asset drift")
    runs=[];frozen=None
    r=prior["runs"][0];out=run(a.assets,r,r["seed"],a.acoustic,frozen);frozen=out["frozen"];runs.append(out)
    reserve=json.loads(a.fresh_inventory.read_text())
    if reserve["asset_hashes"]!=m:raise RuntimeError("reserve manifest")
    seed=4499 if a.acoustic else 4493
    out=run(a.assets,reserve,seed,a.acoustic,frozen);runs.append(out)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"raw.json").write_text(json.dumps(dict(asset_hashes=m,matched_inventory=str(a.matched_inventory),additional_matched_inventory=str(a.fresh_inventory),runs=runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
    for result in runs:
        for record in result["records"]:record.pop("rows")
    (d/"summary.json").write_text(json.dumps(dict(runs=runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
