#!/usr/bin/env python3
"""V187 per-owner source-only novelty calibration for native spike set fusion."""
from __future__ import annotations
import argparse,hashlib,itertools,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_spike_set_identity import extract,selection,WINDOWS,VIEWS
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import DIM,event_bins
from ziwago.research.spike_set_index import SpikeSetFusion
WEIGHTS=(0.,.25,.5,.75,1.);FLOORS=(.75,.8,.85,.9,.95);GAPS=(.1,.15,.2,.25)
def table(index,feat,weight):
    cue,spikes=feat;q=index.center.transform(cue);d=index.support.score(spikes);out=[]
    if q is None and weight<1:return [(None,-float("inf"),-float("inf"),float("inf"))]*2
    for stage in (False,True):
        if weight==1:lo=hi=approx=d
        else:
            lo,hi,approx=index.center.index._bounds(q,stage)
            lo=(1-weight)*lo+weight*d;hi=(1-weight)*hi+weight*d;approx=(1-weight)*approx+weight*d
        lo=lo-2e-15;hi=hi+2e-15;i=int(approx.argmax());other=hi.clone();other[i]=-torch.inf
        out.append((i,float(lo[i]),float(lo[i]-other.max()),float(hi.max())))
    return out
def from_table(rows,floor,gap,weight):
    obs=[]
    for tick,bounds in rows:
        cur=None
        for i,lo,margin,hi in bounds:
            if lo>=floor and margin>=gap:cur=i;break
            if hi<floor or weight==1:break
        obs.append(dict(identity=cur,status="accept" if cur is not None else "uncertain",tick=tick))
    return selection(obs)
def get_index(banks,weight,floor,gap):return {h:SpikeSetFusion(*banks[h],weight=weight,floor=floor,gap=gap) for h in WINDOWS}
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);perm=torch.randperm(DIM,generator=g);eye=torch.eye(DIM);w=torch.cat((eye,(eye+eye[perm])*.5));items=[];xs={h:[] for h in WINDOWS};storage=0;inventory=[]
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);z=torch.zeros(12,DIM);d=x.clone();d[:,torch.randperm(DIM,generator=g)[:2]]=0.;vx={"base":torch.cat((x,z,z)),"delay":torch.cat((z,x,z)),"dropout":torch.cat((d,z,z))}
            target=len(items) if len(items)<40 else None
            if target is not None:
                feat,_,ticks,_=extract(vx["base"],w,seed);storage+=ticks
                if set(feat)!=set(WINDOWS) or any(not f[0].norm() for f in feat.values()):continue
                for win in WINDOWS:xs[win].append(feat[win])
            role="calibration" if len(items)<20 or 40<=len(items)<70 else "test"
            inventory.append(dict(index=name,split="Train",sha256=h,events=rc["events"],identity=target,role=role,stored=target is not None))
            items.append((name,target,role,vx))
            if len(items)==100:break
    if len(items)!=100:raise RuntimeError("insufficient recordings")
    banks={h:(torch.stack([f[0] for f in xs[h]]),torch.stack([f[1] for f in xs[h]])) for h in WINDOWS}
    indexes=get_index(banks,0.,.9,.1);data=[];cal_ticks=0
    for n,target,role,vx in items:
        if role!="calibration":continue
        for v in VIEWS:
            ft,_,ticks,_=extract(vx[v],w,seed);cal_ticks+=ticks
            start=next((i for i,t in enumerate(vx[v]) if t.norm()>0),0)
            tables={a:[(min(ticks,start+h),table(indexes[h],ft[h],a)) for h in sorted(ft)] for a in WEIGHTS}
            data.append((target,v,ticks,tables))
    grid=[];best=None
    for weight,floor,gap in itertools.product(WEIGHTS,FLOORS,GAPS):
        correct=wrong=false=cost=0
        for target,v,ticks,tables in data:
            o=from_table(tables[weight],floor,gap,weight);q=o["identity"];cost+=o["tick"]
            correct+=target is not None and q==target;wrong+=target is not None and q is not None and q!=target;false+=target is None and q is not None
        row=dict(weight=weight,floor=floor,gap=gap,correct=correct,wrong=wrong,false=false,estimated_ticks=cost)
        grid.append(row)
        if wrong or false:continue
        key=(correct,-cost,-weight,floor,gap)
        if best is None or key>best[0]:best=(key,row)
    if best is None:policy=dict(weight=0.,floor=1.,gap=2.,correct=0,wrong=0,false=0)
    else:policy=best[1]
    # Audit selected table against real observed full query traces at calibration.
    selected=get_index(banks,policy["weight"],policy["floor"],policy["gap"])
    cal_rows=[];cal_verify_ticks=0
    for n,target,role,vx in items:
        if role!="calibration":continue
        for v in VIEWS:
            _,obs,t,_=extract(vx[v],w,seed,selected);cal_verify_ticks+=t;cal_rows.append((target,selection(obs)["identity"]))
    actual=dict(correct=sum(t is not None and q==t for t,q in cal_rows),wrong=sum(t is not None and q is not None and q!=t for t,q in cal_rows),false=sum(t is None and q is not None for t,q in cal_rows))
    if any(actual[k]!=policy[k] for k in actual):raise RuntimeError("calibration policy table mismatch")
    rows=[];costs={}
    for arm,idx in (("center",indexes),("calibrated",selected)):
        full=stopped=0
        for n,target,role,vx in items:
            if role!="test":continue
            for v in VIEWS:
                ft,obs,t,_=extract(vx[v],w,seed,idx);full+=t;s=selection(obs)
                for o in obs:
                    h=o["window"];f,b=ft[h];ii=idx[h];q=ii.center.transform(f);d=ii.support.score(b)
                    ref=d if ii.weight==1 else (1-ii.weight)*torch.stack([ii.center.transform(z) for z in banks[h][0]]).double()@q.double()+ii.weight*d if q is not None else torch.zeros(40)
                    sv,ix=ref.sort(descending=True)
                    if o["status"]=="accept" and (o["identity"]!=int(ix[0]) or float(sv[0])<ii.floor or float(sv[0]-sv[1])<ii.gap):raise RuntimeError("exact comparator mismatch")
                _,ob,tt,_=extract(vx[v],w,seed,idx,stop=True);stopped+=tt
                if ob!=obs[:len(ob)] or s!=selection(ob) or tt!=s["tick"]:raise RuntimeError("physical stop mismatch")
                rows.append(dict(seed=seed,index=n,target=target,arm=arm,view=v,selected=s["identity"],full_ticks=t,actual_ticks=tt,early=tt<t))
        costs[arm]=dict(full=full,stopped=stopped)
    return dict(seed=seed,inventory=inventory,storage_ticks=storage,calibration_ticks=cal_ticks,calibration_verify_ticks=cal_verify_ticks,policy=policy,grid=grid,costs=costs,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3373,3389):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["policy"],r["costs"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ("center","calibrated"):
        metrics[arm]={}
        for v in VIEWS:
            rr=[r for r in rows if r["view"]==v and r["arm"]==arm];known=[r for r in rr if r["target"] is not None];novel=[r for r in rr if r["target"] is None]
            metrics[arm][v]=dict(known=len(known),novel=len(novel),correct=sum(r["selected"]==r["target"] for r in known),wrong=sum(r["selected"] is not None and r["selected"]!=r["target"] for r in known),novel_false=sum(r["selected"] is not None for r in novel),actual_ticks=sum(r["actual_ticks"] for r in rr),full_ticks=sum(r["full_ticks"] for r in rr))
    s=dict(metrics=metrics,policies=[r["policy"] for r in runs],costs={a:{c:sum(r["costs"][a][c] for r in runs) for c in ("full","stopped")} for a in ("center","calibrated")},calibration_ticks=sum(r["calibration_ticks"]+r["calibration_verify_ticks"] for r in runs),storage_ticks=sum(r["storage_ticks"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
