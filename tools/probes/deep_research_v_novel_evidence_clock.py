#!/usr/bin/env python3
"""V106 actual visual/acoustic temporal novelty evidence under correlated background."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest as vision_manifest
from tools.probes.deep_research_v_shd_native_memory import manifest as sound_manifest,split_indices,event_bins as sound_bins,DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from tools.probes.deep_research_v_shd_temporal_robustness import previous_inventory
from ziwago.research.nmnist_events import event_bins as vision_bins
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.cusum_onset_clock import CUSUMOnsetClock
from ziwago.research.spatial_evidence_clock import SpatialEvidenceClock
from ziwago.research.dht_read_window import compile_window,current
from ziwago.research.soft_dht_scan import retrieve
from ziwago.research.temporal_anchor_identity import rank_identities,select
CLOCKS=("cusum","overlap","novel_overlap")
KINDS=("base","onset_delay","rotating_diffuse","fixed_diffuse","jittered_diffuse","dropout")
@torch.no_grad()
def capture(owner,snapshot,digest,x,raw):
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("native source rollback")
    h=owner.episodic;r={c:{} for c in CLOCKS};bins={c:{} for c in CLOCKS};clocks={c:(CUSUMOnsetClock(.25,1.5,(16,31,46)) if c=="cusum" else SpatialEvidenceClock(c)) for c in CLOCKS}
    for k,v in enumerate(x):
        tick=owner.tick_n;sub=h.tick_n;present=bool(v.norm())
        out=owner.tick(v,ach=.7,adenosine=.1,learn=False,token_event=present)
        if owner.tick_n!=tick+1 or h.tick_n!=sub+1:raise RuntimeError("physical tick mismatch")
        for c,clk in clocks.items():
            i=clk.step(float(raw[k].sum())) if c=="cusum" else clk.step(raw[k])
            if i is not None:
                p=torch.relu(h.dg_to_ca3_sparse(out.hippo.dg))*(.5+.5*.7)
                if h._has_informative_ca3_pattern(p):
                    r[c][i]=(out.hippo.ec.clone(),out.hippo.dg.clone(),p.clone(),h._context_ema.clone());bins[c][i]=k
    return r,bins
def samples(modality,path,excluded,hashes,seed):
    rng=np.random.default_rng(seed)
    if modality=="vision":
        with zipfile.ZipFile(path/"Train.zip") as f:
            names=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in excluded]
            for name in rng.permutation(names):
                name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rec=vision_bins(raw)
                row=dict(index=name,sha256=h,events=rec["events"])
                if h in hashes or rec["cropped"]:row["role"]="excluded";yield row,None;continue
                hashes.add(h);yield row,x
    else:
        import h5py
        with h5py.File(path/"shd_train.h5","r") as f:
            labels=f["labels"][:];sp=f["extra/speaker"][:]
            ids=split_indices(labels,sp,set(map(int,sp)),5,seed+10000,excluded)
            for i in rng.permutation(ids):
                i=int(i);x,n,c=sound_bins(f["spikes/times"][i],f["spikes/units"][i])
                row=dict(index=i,split="train",speaker=int(sp[i]),label=int(labels[i]),events=n,input_sha256=data_sha256(x))
                if c:row["role"]="duration_exclusion";yield row,None;continue
                yield row,x
@torch.no_grad()
def run(modality,path,ex,hashes,seed):
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64);owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
    recv={c:DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic for c in CLOCKS};g=torch.Generator().manual_seed(seed+7);catalog={c:{} for c in CLOCKS};items=[];inventory=[];rows=[];ticks=0
    for row,x in samples(modality,path,ex,hashes,seed):
        name=row["index"]
        if x is None:inventory.append(row);continue
        z=torch.zeros(24,DIM);gap=z[:12];drop=torch.randperm(DIM,generator=g)[:2];d=x.clone();d[:,drop]=0.
        perm=torch.randperm(DIM,generator=g);rot=gap.clone();fixed=gap.clone();jitter=gap.clone()
        for i in range(12):
            rot[i,perm[(i%8)*4:(i%8+1)*4]]=.5;fixed[i,perm[:4]]=.5;jitter[i,perm[:4]]=.4+.2*torch.rand(4,generator=g)
        row["artificial_prelude_channels"]=perm.tolist()
        views=dict(base=torch.cat((x,z)),onset_delay=torch.cat((gap,x,gap)),rotating_diffuse=torch.cat((rot,x,gap)),fixed_diffuse=torch.cat((fixed,x,gap)),jittered_diffuse=torch.cat((jitter,x,gap)),dropout=torch.cat((d,z)))
        obs={};bins={}
        for k,v in views.items():
            a=normalize_stream(v,"channel_fast");obs[k],bins[k]=capture(owner,snapshot,base,a,v);ticks+=len(a)
        row["anchor_bins"]=bins
        if any(len(obs["base"][c])!=3 for c in CLOCKS):row["role"]="base_anchor_refused";inventory.append(row);continue
        target=None
        if len(items)<20:
            target=len(items)
            for c in CLOCKS:
                for i,(ec,dg,ca3,ctx) in obs["base"][c].items():
                    h=recv[c];ep=h.vsa_dht.next_ep_id
                    if not h.store_episode(ec,dg,ca3,error=.5,uncertainty=.3,context=ctx) or ep not in h.vsa_dht.episodes_vsa:raise RuntimeError("actual native write refused")
                    catalog[c][ep]=(target,i)
        row.update(role="stored" if target is not None else "unstored",identity=target);inventory.append(row);items.append((name,target,obs))
        if len(items)==30:break
    if len(items)!=30 or any(len(m)!=60 for m in catalog.values()):raise RuntimeError("insufficient complete anchor identities")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("final source rollback")
    for c,h in recv.items():
        d=h.vsa_dht;snap,window=compile_window(d)
        if set(catalog[c])!=set(d.episodes_vsa):raise RuntimeError("native anchor inventory changed")
        for name,target,obs in items:
            for kind,by in obs.items():
                views=by[c];qs={i:{} for i in range(3)}
                for i,(ec,dg,ca3,ctx) in views.items():
                    q=h.modality_codes(ec,dg,ca3,context=ctx);res=retrieve(snap,q,radius=4,top_k=len(catalog[c]));qs[i]=dict(zip(res["top_episode_ids"],res["top_scores"],strict=True))
                rank=rank_identities(qs,catalog[c],"aligned_mean");selected=select(rank,.4,.1)
                rows.append(dict(modality=modality,seed=seed,index=name,target=target,kind=kind,clock=c,top5=rank[:5],selected=selected,available_anchors=len(views)))
        if not current(d,window):raise RuntimeError("native current receipt changed")
    return dict(modality=modality,seed=seed,inventory=inventory,actual_source_ticks=ticks,actual_dht_writes=sum(len(x) for x in catalog.values()),catalog=catalog,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--vision",type=Path,required=True);q.add_argument("--sound",type=Path,required=True);q.add_argument("--classifier",type=Path,required=True);q.add_argument("--visual-prior",type=Path,action="append",required=True);q.add_argument("--sound-prior",type=Path,action="append",required=True);q.add_argument("--prior-idle",type=Path,required=True);q.add_argument("--prior-cross",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m={"vision":vision_manifest(a.vision),"sound":sound_manifest(a.sound)};pc=json.loads(a.classifier.read_text())
    if pc["asset_hashes"]!=m["vision"]:raise ValueError("archive mismatch")
    v_ex={r["name"] for r in pc["inventory"]+pc["exclusions"] if r["split"]=="Train"};hashes={r["sha256"] for r in pc["inventory"]+pc["exclusions"]}
    for p in a.visual_prior:
        z=json.loads(p.read_text())
        if z["asset_hashes"]!=m["vision"]:raise ValueError("archive mismatch")
        v_ex.update(x["index"] for x in z["inventory"]);hashes.update(x.get("recording_sha256",x.get("sha256")) for x in z["inventory"])
    s_ex=previous_inventory(a.sound_prior,m["sound"])["train"]
    idle=json.loads(a.prior_idle.read_text())
    if idle["asset_hashes"]["shd"]!=m["sound"]:raise ValueError("archive mismatch")
    s_ex.update(x["index"] for x in idle["rows"] if x["source"]=="shd_train")
    cross=json.loads(a.prior_cross.read_text())
    if cross["asset_hashes"]!=m:raise ValueError("cross-modal archive mismatch")
    v_ex.update(x["index"] for x in cross["inventory"] if x["modality"]=="vision")
    hashes.update(x["sha256"] for x in cross["inventory"] if x["modality"]=="vision")
    s_ex.update(x["index"] for x in cross["inventory"] if x["modality"]=="sound")
    runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for mod,path,ex,seeds in (("vision",a.vision,v_ex,(2053,2063)),("sound",a.sound,s_ex,(2069,2081))):
        for seed in seeds:
            r=run(mod,path,ex,hashes,seed);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r);print(mod,seed,r["actual_source_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x|{"modality":r["modality"],"seed":r["seed"]} for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for mod in ("vision","sound"):
        for c in CLOCKS:
            for kind in KINDS:
                x=[r for r in rows if (r["modality"],r["clock"],r["kind"])==(mod,c,kind)];known=[r for r in x if r["target"] is not None];novel=[r for r in x if r["target"] is None]
                metrics[f"{mod}:{c}:{kind}"]=dict(stored=len(known),novel=len(novel),top1=sum(r["top5"][0][0]==r["target"] and r["top5"][0][1]>0 for r in known),correct=sum(r["selected"]==r["target"] for r in known),wrong=sum(r["selected"] is not None and r["selected"]!=r["target"] for r in known),novel_false=sum(r["selected"] is not None for r in novel),missing_anchor=sum(r["available_anchors"]<3 for r in x))
    s=dict(metrics=metrics,actual_source_ticks=sum(r["actual_source_ticks"] for r in runs),actual_dht_writes=sum(r["actual_dht_writes"] for r in runs),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
