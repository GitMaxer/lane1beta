#!/usr/bin/env python3
"""V176 actual native sensor-time prefix policy and physically stopped independent local rollouts."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from tools.probes.deep_research_v_shd_native_memory import fit_readout,predict_readout
from ziwago.research.nmnist_events import event_bins,DIM
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.prefix_selective import observation,decide,fit_policy
from ziwago.organism.trainer_handoff import data_sha256
WINDOWS=(20,40,60,84);VIEWS=("base","delay","dropout")
@torch.no_grad()
def extract(x,w,seed,models=None,policy=None):
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64)
    syn=GenesisSynapse(DIM,64,USSynapseCfg(density=.1),seed=seed);syn.mask.copy_(w>0);syn._invalidate_mask_cache();syn.w_slow.copy_(2.*w);syn.w_fast.zero_();syn.externally_clocked=True;syn.learning_enabled=False;syn.glutamine_rate=16.
    start=None;count=torch.zeros(64);features={};obs=[];ticks=0;all_spikes=0
    for t,v in enumerate(x):
        if start is None and v.norm()>0:start=t
        ampa=syn.drive(v[None]);out=pool.step(ampa,zero,zero,capture_refractory_dwell=True);s=out.refractory_dwell_summary
        if not s["valid"] or s["emitted_supra_count"]!=int(out.s.sum()):raise RuntimeError("native comparator receipt mismatch")
        if start is not None:count+=out.s[0]
        all_spikes+=int(out.s.sum());syn.advance_time(1.,s_pre=v,s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=True);ticks+=1
        elapsed=t-start+1 if start is not None else 0
        if elapsed in WINDOWS or t==len(x)-1:
            # Final model always gets a feature, even if window84 was clipped.
            key=elapsed if elapsed in WINDOWS else WINDOWS[-1]
            if key in features:continue
            u=syn.u_syn[syn.mask.to(torch.long).argmax(0),torch.arange(DIM)];resource=(1-u).repeat(2);feature=torch.cat((count/max(1,elapsed),resource));features[key]=feature
            if models is not None:
                o=observation(predict_readout(models[key],feature[None])[0],ticks);o.update(window=key,feature_sha256=data_sha256(feature));obs.append(o)
                if policy is not None and decide(obs,policy["margin"],policy["agreement"])["selected"] is not None:break
            if key==WINDOWS[-1]:break
    return features,obs,ticks,all_spikes
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);perm=torch.randperm(DIM,generator=g);eye=torch.eye(DIM);w=torch.cat((eye,(eye+eye[perm])*.5));inventory=[];records={"fit":[],"validation":[],"test":[]};ticks=0
    for split,quota in (("Train",8),("Test",4)):
        with zipfile.ZipFile(path/(split+".zip")) as f:
            names=[n for n in f.namelist() if n.endswith(".bin") and n not in ex]
            for label in range(10):
                selected=0
                for name in rng.permutation(sorted(n for n in names if int(n.split("/")[1])==label)):
                    name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
                    if h in hashes or rc["cropped"]:continue
                    hashes.add(h);z=torch.zeros(12,DIM);d=x.clone();d[:,torch.randperm(DIM,generator=g)[:2]]=0.;vx={"base":torch.cat((x,z,z)),"delay":torch.cat((z,x,z)),"dropout":torch.cat((d,z,z))}
                    role=("fit" if selected<6 else "validation") if split=="Train" else "test";inventory.append(dict(index=name,split=split,role=role,label=label,sha256=h,events=rc["events"]))
                    records[role].append((name,label,vx));selected+=1
                    if selected==quota:break
                if selected!=quota:raise RuntimeError("insufficient balanced source")
    xs={h:[] for h in WINDOWS};ys=[]
    for n,label,vx in records["fit"]:
        for v in ("base","delay"):
            f,_,t,_=extract(vx[v],w,seed);ticks+=t
            if set(f)!=set(WINDOWS):raise RuntimeError("missing actual prefix")
            for h in WINDOWS:xs[h].append(f[h])
            ys.append(label)
    y=torch.nn.functional.one_hot(torch.tensor(ys),10).float()
    models={h:fit_readout(torch.stack(xs[h]),y,ridge=.1,normalize=True) for h in WINDOWS}
    cal=[]
    for n,label,vx in records["validation"]:
        for v in VIEWS:
            _,obs,t,_=extract(vx[v],w,seed,models);ticks+=t;cal.append(dict(index=n,label=label,view=v,obs=obs))
    policy=fit_policy(cal);rows=[];full_ticks=stop_ticks=0
    for n,label,vx in records["test"]:
        for v in VIEWS:
            _,obs,t,s=extract(vx[v],w,seed,models);full_ticks+=t;expected=decide(obs,policy["margin"],policy["agreement"])
            _,actual,tt,sp=extract(vx[v],w,seed,models,policy);stop_ticks+=tt;actual_dec=decide(actual,policy["margin"],policy["agreement"])
            if actual!=obs[:len(actual)] or expected!=actual_dec or tt!=expected["tick"]:raise RuntimeError("physical early-prefix decision mismatch")
            rows.append(dict(seed=seed,index=n,label=label,view=v,full_prediction=obs[-1]["winner"],selected=actual_dec["selected"],actual_ticks=tt,full_ticks=t,actual_spikes=sp,full_spikes=s,observer_equal=True))
    return dict(seed=seed,inventory=inventory,calibration=cal,policy=policy,actual_train_calibration_ticks=ticks,actual_full_test_ticks=full_ticks,actual_stop_test_ticks=stop_ticks,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (3221,3229):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["policy"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for v in VIEWS:
        rr=[r for r in rows if r["view"]==v];metrics[v]=dict(n=len(rr),full_correct=sum(r["full_prediction"]==r["label"] for r in rr),selected_correct=sum(r["selected"]==r["label"] for r in rr),selected_wrong=sum(r["selected"] is not None and r["selected"]!=r["label"] for r in rr),actual_ticks=sum(r["actual_ticks"] for r in rr),full_ticks=sum(r["full_ticks"] for r in rr),actual_spikes=sum(r["actual_spikes"] for r in rr),full_spikes=sum(r["full_spikes"] for r in rr))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_train_calibration_ticks","actual_full_test_ticks","actual_stop_test_ticks")},release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
