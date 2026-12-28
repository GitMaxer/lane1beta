#!/usr/bin/env python3
"""V100 actual visual onset qualification under low/strong false prelude bursts."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_shd_native_memory import DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from ziwago.research.nmnist_events import event_bins
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.causal_anchor_clock import AnchorClock
from ziwago.research.mass_qualified_onset import MassQualifiedOnset
from ziwago.research.cusum_onset_clock import CUSUMOnsetClock
from ziwago.research.dht_read_window import compile_window,current
from ziwago.research.soft_dht_scan import retrieve
from ziwago.research.temporal_anchor_identity import rank_identities,select
CLOCKS=("physical","onset","event","confirmed_onset","mass_onset","cusum")
KINDS=("base","onset_delay","low_prelude","strong_prelude","dropout")
@torch.no_grad()
def capture(owner,snapshot,digest,x,raw):
    if raw.shape!=x.shape:raise ValueError("raw/normalized stream mismatch")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("native source rollback")
    h=owner.episodic;r={c:{} for c in CLOCKS};bins={c:{} for c in CLOCKS};clocks={c:(MassQualifiedOnset(.25,3,(16,31,46)) if c=="mass_onset" else CUSUMOnsetClock(.25,1.5,(16,31,46)) if c=="cusum" else AnchorClock(c,(16,31,46))) for c in CLOCKS}
    for k,v in enumerate(x):
        tick=owner.tick_n;sub=h.tick_n;present=bool(v.norm())
        out=owner.tick(v,ach=.7,adenosine=.1,learn=False,token_event=present)
        if owner.tick_n!=tick+1 or h.tick_n!=sub+1:raise RuntimeError("physical tick mismatch")
        for c,clk in clocks.items():
            i=clk.step(float(raw[k].sum())) if c in ("mass_onset","cusum") else clk.step(present)
            if i is not None:
                ca_pattern=torch.relu(h.dg_to_ca3_sparse(out.hippo.dg))*(.5+.5*.7)
                if h._has_informative_ca3_pattern(ca_pattern):
                    r[c][i]=(out.hippo.ec.clone(),out.hippo.dg.clone(),ca_pattern.clone(),h._context_ema.clone());bins[c][i]=k
    return r,bins
@torch.no_grad()
def run(path,ex,hashes,seed):
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64);owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
    recv={c:DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic for c in CLOCKS};g=torch.Generator().manual_seed(seed+7);rng=np.random.default_rng(seed);catalog={c:{} for c in CLOCKS};items=[];inventory=[];rows=[];ticks=0
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rec=event_bins(raw)
            row=dict(index=name,sha256=h,events=rec["events"])
            if h in hashes or rec["cropped"]:row["role"]="excluded";inventory.append(row);continue
            hashes.add(h);z=torch.zeros(12,DIM);gap=z[:8];drop=torch.randperm(DIM,generator=g)[:2];d=x.clone();d[:,drop]=0.
            low=gap.clone();strong=gap.clone();ch=torch.randperm(DIM,generator=g)[:3]
            low[torch.arange(3),ch]=.04;strong[torch.arange(3),ch]=.35
            row["artificial_prelude_channels"]=ch.tolist()
            views=dict(base=torch.cat((x,z)),onset_delay=torch.cat((gap,x,z[:4])),low_prelude=torch.cat((low,x,z[:4])),strong_prelude=torch.cat((strong,x,z[:4])),dropout=torch.cat((d,z)))
            obs={};bins={}
            for k,v in views.items():
                a=normalize_stream(v,"channel_fast");obs[k],bins[k]=capture(owner,snapshot,base,a,v);ticks+=len(a)
            row["anchor_bins"]=bins
            if any(len(obs["base"][c])!=3 for c in CLOCKS):row["role"]="base_anchor_refused";inventory.append(row);continue
            target=None
            if len(items)<25:
                target=len(items)
                for c in CLOCKS:
                    for i,(ec,dg,ca3,ctx) in obs["base"][c].items():
                        h=recv[c];ep=h.vsa_dht.next_ep_id
                        if not h.store_episode(ec,dg,ca3,error=.5,uncertainty=.3,context=ctx) or ep not in h.vsa_dht.episodes_vsa:raise RuntimeError("actual native write refused")
                        catalog[c][ep]=(target,i)
            row.update(role="stored" if target is not None else "unstored",identity=target);inventory.append(row);items.append((name,target,obs))
            if len(items)==40:break
    if len(items)!=40 or any(len(m)!=75 for m in catalog.values()):raise RuntimeError("insufficient complete anchor identities")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("final source rollback")
    for c,h in recv.items():
        d=h.vsa_dht;snap,window=compile_window(d)
        if set(catalog[c])!=set(d.episodes_vsa):raise RuntimeError("native anchor inventory changed")
        for name,target,obs in items:
            for kind,by in obs.items():
                views=by[c];qs={i:{} for i in range(3)}
                for i,(ec,dg,ca3,ctx) in views.items():
                    q=h.modality_codes(ec,dg,ca3,context=ctx);res=retrieve(snap,q,radius=4,top_k=len(catalog[c]))
                    qs[i]=dict(zip(res["top_episode_ids"],res["top_scores"],strict=True))
                rank=rank_identities(qs,catalog[c],"aligned_mean");selected=select(rank,.4,.1)
                rows.append(dict(seed=seed,index=name,target=target,kind=kind,clock=c,top5=rank[:5],selected=selected,available_anchors=len(views)))
        if not current(d,window):raise RuntimeError("native DHT current receipt changed")
    return dict(seed=seed,inventory=inventory,actual_source_ticks=ticks,actual_dht_writes=sum(len(x) for x in catalog.values()),catalog=catalog,rows=rows)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--classifier",type=Path,required=True);p.add_argument("--prior",type=Path,action="append",required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);pc=json.loads(a.classifier.read_text())
    if pc["asset_hashes"]!=m:raise ValueError("archive mismatch")
    ex={r["name"] for r in pc["inventory"]+pc["exclusions"] if r["split"]=="Train"};hashes={r["sha256"] for r in pc["inventory"]+pc["exclusions"]}
    for p0 in a.prior:
        pi=json.loads(p0.read_text())
        if pi["asset_hashes"]!=m:raise ValueError("archive mismatch")
        ex.update(x["index"] for x in pi["inventory"]);hashes.update(x.get("recording_sha256",x.get("sha256")) for x in pi["inventory"])
    runs=[];rows=[];d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    for seed in (1997,1999):
        r=run(a.assets,ex,hashes,seed);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_source_ticks"],flush=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for c in CLOCKS:
        for kind in KINDS:
            x=[r for r in rows if (r["clock"],r["kind"])==(c,kind)];known=[r for r in x if r["target"] is not None];novel=[r for r in x if r["target"] is None]
            metrics[f"{c}:{kind}"]=dict(stored=len(known),novel=len(novel),top1=sum(r["top5"][0][0]==r["target"] and r["top5"][0][1]>0 for r in known),correct=sum(r["selected"]==r["target"] for r in known),wrong=sum(r["selected"] is not None and r["selected"]!=r["target"] for r in known),novel_false=sum(r["selected"] is not None for r in novel),missing_anchor=sum(r["available_anchors"]<3 for r in x))
    s=dict(metrics=metrics,actual_source_ticks=sum(r["actual_source_ticks"] for r in runs),actual_dht_writes=sum(r["actual_dht_writes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
