#!/usr/bin/env python3
"""V88 actual visual event multiple temporal anchors; no native gate authority."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_shd_native_memory import DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from ziwago.research.nmnist_events import event_bins,decode_events
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.dht_read_window import compile_window,current
from ziwago.research.soft_dht_scan import retrieve
from ziwago.research.temporal_anchor_identity import rank_identities,select
ANCHORS=(20,37,54)
MODES=("middle","aligned_mean","any_mean","aligned_min")
KINDS=("base","onset_delay","fluctuating","dropout")
@torch.no_grad()
def capture(owner,snapshot,digest,x):
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("native source rollback")
    h=owner.episodic;r={}
    for k,v in enumerate(x):
        tick=owner.tick_n;sub=h.tick_n
        out=owner.tick(v,ach=.7,adenosine=.1,learn=False,token_event=bool(v.norm()))
        if owner.tick_n!=tick+1 or h.tick_n!=sub+1:raise RuntimeError("native physical tick mismatch")
        if k in ANCHORS:
            raw=torch.relu(h.dg_to_ca3_sparse(out.hippo.dg))*(.5+.5*.7)
            if h._has_informative_ca3_pattern(raw):r[ANCHORS.index(k)]=(out.hippo.ec.clone(),out.hippo.dg.clone(),raw.clone(),h._context_ema.clone())
    return r
@torch.no_grad()
def run(path,ex,hashes,seed):
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64);owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
    recv=DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic;g=torch.Generator().manual_seed(seed+7);rng=np.random.default_rng(seed);catalog={};items=[];inventory=[];rows=[];ticks=events=0
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rec=event_bins(raw)
            row=dict(index=name,sha256=h,events=rec["events"],label=int(name.split("/")[1]))
            if h in hashes or rec["cropped"]:row["role"]="excluded";inventory.append(row);continue
            hashes.add(h);z=torch.zeros(12,DIM);onset=torch.zeros(8,DIM)
            fluct=1.+.1*torch.where(torch.rand(x.shape,generator=g)>.5,1.,-1.)
            drop=torch.randperm(DIM,generator=g)[:2];d=x.clone();d[:,drop]=0.
            xx,yy,p,_,_=decode_events(raw);channels=((yy*4//34)*4+xx*4//34)*2+p
            removed=int(np.isin(channels,drop.numpy()).sum())
            views=dict(base=torch.cat((x,z)),onset_delay=torch.cat((onset,x,z[:4])),fluctuating=torch.cat((x*fluct,z)),dropout=torch.cat((d,z)))
            obs={}
            for k,v in views.items():
                a=normalize_stream(v,"channel_fast");obs[k]=capture(owner,snapshot,base,a);ticks+=len(a);events+=rec["events"]-(removed if k=="dropout" else 0)
            row.update(removed_source_events=removed,anchor_receipts={k:{str(i):data_sha256(v) for i,v in y.items()} for k,y in obs.items()})
            if len(obs["base"])!=3:row["role"]="base_anchor_refused";inventory.append(row);continue
            target=None
            if len(items)<30:
                target=len(items)
                for i,(ec,dg,ca3,ctx) in obs["base"].items():
                    ep=recv.vsa_dht.next_ep_id
                    if not recv.store_episode(ec,dg,ca3,error=.5,uncertainty=.3,context=ctx):raise RuntimeError("actual native write refused")
                    if ep not in recv.vsa_dht.episodes_vsa:raise RuntimeError("native ID absent after write")
                    catalog[ep]=(target,i)
            row.update(role="stored" if target is not None else "unstored",identity=target);inventory.append(row);items.append((name,target,obs))
            if len(items)==45:break
    if len(items)!=45 or len(catalog)!=90:raise RuntimeError("insufficient complete native anchor identities")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("final source rollback mismatch")
    d=recv.vsa_dht;snap,window=compile_window(d)
    if set(catalog)!=set(d.episodes_vsa):raise RuntimeError("native anchor inventory changed")
    for name,target,obs in items:
        for kind,views in obs.items():
            qs={i:{} for i in range(3)}
            for i,(ec,dg,ca3,ctx) in views.items():
                q=recv.modality_codes(ec,dg,ca3,context=ctx);res=retrieve(snap,q,radius=4,top_k=len(catalog))
                qs[i]=dict(zip(res["top_episode_ids"],res["top_scores"],strict=True))
            for mode in MODES:
                r=rank_identities(qs,catalog,mode);chosen=select(r,.4,.1)
                rows.append(dict(seed=seed,index=name,target=target,kind=kind,mode=mode,top5=r[:5],selected=chosen,available_anchors=len(views)))
    if not current(d,window):raise RuntimeError("native DHT current receipt changed")
    return dict(seed=seed,inventory=inventory,actual_source_ticks=ticks,actual_events=events,actual_dht_writes=len(catalog),catalog={str(k):v for k,v in catalog.items()},rows=rows)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--prior-classifier",type=Path,required=True);p.add_argument("--prior-identity",type=Path,action="append",required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);pc=json.loads(a.prior_classifier.read_text())
    if pc["asset_hashes"]!=m:raise ValueError("archive mismatch")
    ex={r["name"] for r in pc["inventory"]+pc["exclusions"] if r["split"]=="Train"};hashes={r["sha256"] for r in pc["inventory"]+pc["exclusions"]}
    for p0 in a.prior_identity:
        pi=json.loads(p0.read_text())
        if pi["asset_hashes"]!=m:raise ValueError("archive mismatch")
        ex.update(x["index"] for x in pi["inventory"]);hashes.update(x["recording_sha256"] for x in pi["inventory"])
    runs=[];rows=[];d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    for seed in (1823,1831):
        r=run(a.assets,ex,hashes,seed);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_source_ticks"],flush=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for mode in MODES:
        for kind in KINDS:
            x=[r for r in rows if (r["mode"],r["kind"])==(mode,kind)];known=[r for r in x if r["target"] is not None];novel=[r for r in x if r["target"] is None]
            metrics[f"{mode}:{kind}"]=dict(stored=len(known),novel=len(novel),top1=sum(r["top5"][0][0]==r["target"] and r["top5"][0][1]>0 for r in known),correct=sum(r["selected"]==r["target"] for r in known),wrong=sum(r["selected"] is not None and r["selected"]!=r["target"] for r in known),novel_false=sum(r["selected"] is not None for r in novel),missing_anchor=sum(r["available_anchors"]<3 for r in x))
    s=dict(metrics=metrics,actual_source_ticks=sum(r["actual_source_ticks"] for r in runs),actual_events=sum(r["actual_events"] for r in runs),actual_dht_writes=sum(r["actual_dht_writes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
