#!/usr/bin/env python3
"""V179 training-only centered native prefix identity, fixed early certificate."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import event_bins,DIM
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.spike_set_index import SpikeSetFusion
from ziwago.organism.trainer_handoff import data_sha256
ARMS={"center":(0.,.9),"dice":(1.,.8),"fusion":(.25,.8)}
WINDOWS=(20,40,60,84);VIEWS=("base","delay","dropout")
def selection(obs):
    prev=None
    for o in obs:
        cur=o["identity"] if o["status"]=="accept" else None
        if cur is not None and cur==prev:return dict(identity=cur,tick=o["tick"])
        prev=cur
    return dict(identity=None,tick=obs[-1]["tick"])
@torch.no_grad()
def extract(x,w,seed,indexes=None,stop=False):
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64)
    syn=GenesisSynapse(DIM,64,USSynapseCfg(density=.1),seed=seed);syn.mask.copy_(w>0);syn._invalidate_mask_cache();syn.w_slow.copy_(2.*w);syn.w_fast.zero_();syn.externally_clocked=True;syn.learning_enabled=False;syn.glutamine_rate=16.
    start=None;count=torch.zeros(64);support=torch.zeros(5,64,dtype=torch.bool);features={};obs=[];ticks=0;spikes=0
    for t,v in enumerate(x):
        if start is None and v.norm()>0:start=t
        ampa=syn.drive(v[None]);out=pool.step(ampa,zero,zero,capture_refractory_dwell=True);s=out.refractory_dwell_summary
        if not s["valid"] or s["emitted_supra_count"]!=int(out.s.sum()):raise RuntimeError("native comparator receipt mismatch")
        if start is not None:
            count+=out.s[0];support[min((t-start)//20,4)]|=out.s[0].bool()
        spikes+=int(out.s.sum());syn.advance_time(1.,s_pre=v,s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=True);ticks+=1
        elapsed=t-start+1 if start is not None else 0
        if elapsed in WINDOWS or t==len(x)-1:
            key=elapsed if elapsed in WINDOWS else WINDOWS[-1]
            if key in features:continue
            u=syn.u_syn[syn.mask.to(torch.long).argmax(0),torch.arange(DIM)];f=torch.cat((count/max(1,elapsed),(1-u).repeat(2)))
            f=torch.nn.functional.normalize(f,dim=0);features[key]=(f,support.flatten().clone())
            if indexes is not None:
                r=indexes[key].select(f,features[key][1]) if f.norm()>0 else dict(identity=None,status="uncertain")
                o=dict(window=key,tick=ticks,identity=r["identity"],status=r["status"],feature_sha256=data_sha256(f),support_sha256=data_sha256(features[key][1]));obs.append(o)
                if stop and selection(obs)["identity"] is not None:break
            if key==WINDOWS[-1]:break
    return features,obs,ticks,spikes
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);perm=torch.randperm(DIM,generator=g);eye=torch.eye(DIM);w=torch.cat((eye,(eye+eye[perm])*.5));inventory=[];items=[];xs={h:[] for h in WINDOWS};storage_ticks=0
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);z=torch.zeros(12,DIM);d=x.clone();d[:,torch.randperm(DIM,generator=g)[:2]]=0.;vx={"base":torch.cat((x,z,z)),"delay":torch.cat((z,x,z)),"dropout":torch.cat((d,z,z))}
            target=len(items) if len(items)<30 else None
            if target is not None:
                feat,_,ticks,_=extract(vx["base"],w,seed);storage_ticks+=ticks
                if set(feat)!=set(WINDOWS) or any(not f[0].norm() for f in feat.values()):continue
                for win in WINDOWS:xs[win].append(feat[win])
            inventory.append(dict(index=name,split="Train",sha256=h,events=rc["events"],identity=target,role="stored" if target is not None else "novel"))
            items.append((name,target,vx))
            if len(items)==45:break
    if len(items)!=45:raise RuntimeError("insufficient actual source")
    banks={h:(torch.stack([f[0] for f in xs[h]]),torch.stack([f[1] for f in xs[h]])) for h in WINDOWS}
    rows=[];arm_counts={};reports={}
    for arm,(weight,floor) in ARMS.items():
        indexes={h:SpikeSetFusion(*banks[h],weight=weight,floor=floor) for h in WINDOWS}
        centered={h:torch.stack([indexes[h].center.transform(q) for q in banks[h][0]]) for h in WINDOWS}
        full_ticks=stop_ticks=0
        for n,target,vx in items:
            for v in VIEWS:
                ft,obs,t,spikes=extract(vx[v],w,seed,indexes);full_ticks+=t;expected=selection(obs)
                for o in obs:
                    h=o["window"];q=indexes[h].center.transform(ft[h][0]);d=indexes[h].support.score(ft[h][1])
                    score=d if weight==1 else (1-weight)*(centered[h].double()@q.double())+weight*d if q is not None else torch.zeros(30)
                    sv,ix=score.sort(descending=True)
                    if o["status"]=="accept" and (o["identity"]!=int(ix[0]) or float(sv[0])<floor or float(sv[0]-sv[1])<.1):raise RuntimeError("certified identity disagreement")
                _,actual,tt,sp=extract(vx[v],w,seed,indexes,stop=True);stop_ticks+=tt
                if actual!=obs[:len(actual)] or expected!=selection(actual) or tt!=expected["tick"]:raise RuntimeError("physical early stop mismatch")
                rows.append(dict(seed=seed,index=n,target=target,view=v,arm=arm,selected=expected["identity"],actual_ticks=tt,full_ticks=t,actual_spikes=sp,full_spikes=spikes,early=tt<t))
        arm_counts[arm]=dict(full=full_ticks,stopped=stop_ticks);reports[arm]={h:indexes[h].report() for h in WINDOWS}
    return dict(seed=seed,inventory=inventory,actual_storage_ticks=storage_ticks,counts=arm_counts,index_bytes=reports,rows=rows)

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (3313, 3319):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["counts"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for arm in ARMS:
        metrics[arm]={}
        for v in VIEWS:
            rr=[r for r in rows if r["view"]==v and r["arm"]==arm];known=[r for r in rr if r["target"] is not None];novel=[r for r in rr if r["target"] is None]
            metrics[arm][v]=dict(known=len(known),novel=len(novel),correct=sum(r["selected"]==r["target"] for r in known),wrong=sum(r["selected"] is not None and r["selected"]!=r["target"] for r in known),novel_false=sum(r["selected"] is not None for r in novel),actual_ticks=sum(r["actual_ticks"] for r in rr),full_ticks=sum(r["full_ticks"] for r in rr),early=sum(r["early"] for r in rr))
    s=dict(metrics=metrics,counts={a:{c:sum(r["counts"][a][c] for r in runs) for c in ("full","stopped")} for a in ARMS},storage_ticks=sum(r["actual_storage_ticks"] for r in runs),index_bytes=runs[0]["index_bytes"],release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
