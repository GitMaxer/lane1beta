#!/usr/bin/env python3
"""V42 exact full-score packed DHT on actual native recorded episodes."""
from __future__ import annotations
import argparse,json,sys,time,statistics
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.packed_dht_scan import build,still_current,retrieve,scalar_oracle
from ziwago.research.native_revision import owner_sha256

@torch.no_grad()
def run(seed,n):
    g=torch.Generator().manual_seed(seed)
    owner=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=seed);h=owner.episodic
    d=h.vsa_dht;inventory=[];clusters=torch.randn(32,32,generator=g)
    for i in range(n):
        x=clusters[i%32][None]+.5*torch.randn(1,32,generator=g)
        tick=h.tick_n
        out=h.step(x,ach=.7,adenosine=.1,learn=False)
        if h.tick_n!=tick+1:raise RuntimeError("native clock mismatch")
        context=h._context_ema.clone();ep=d.next_ep_id
        if not h.store_episode(out.ec,out.dg,out.ca3,error=.1+(i%7)*.15,uncertainty=.3,context=context):
            raise RuntimeError("native episode write refused")
        if ep not in d.episodes_vsa:raise RuntimeError("missing native DHT receipt")
        inventory.append((ep,out.ec.clone(),out.dg.clone(),out.ca3.clone(),context))
    before=owner_sha256(owner)
    t=time.perf_counter();snap=build(d);compile_time=time.perf_counter()-t
    t=time.perf_counter();assert still_current(d,snap);validation_time=time.perf_counter()-t
    rows=[]
    for i in torch.randperm(n,generator=g)[:32].tolist():
        ep,ec,dg,ca3,context=inventory[i]
        for noise in (0.,.10,.35):
            if noise:
                e=ec+noise*torch.randn(ec.shape,generator=g)
                dg2=h.dg_code(e,track_usage=False);c=ca3+noise*torch.randn(ca3.shape,generator=g);ctx=context+noise*torch.randn(context.shape,generator=g)
                q=h.modality_codes(e,dg2,c,context=ctx)
            else:q=h.modality_codes(ec,dg,ca3,context=context)
            t=time.perf_counter();native=d.retrieve_multiprobe(q,ca1_mismatch=.3,top_k=5);nt=time.perf_counter()-t
            t=time.perf_counter();ref=scalar_oracle(d,q,5);st=time.perf_counter()-t
            t=time.perf_counter();packed=retrieve(snap,q,5);pt=time.perf_counter()-t
            if any(packed[k]!=v for k,v in ref.items()):raise RuntimeError("packed/scalar receipt mismatch")
            rows.append(dict(seed=seed,n=n,noise=noise,target=ep,native_ids=native["top_episode_ids"],full_ids=packed["top_episode_ids"],
                native_scores=native["top_scores"],full_scores=packed["top_scores"],full_shard_hits=packed["top_shard_hits"],
                native_records=native["inspected_records"],full_records=packed["scored_shard_records"],native_seconds=nt,scalar_checked_seconds=st,packed_snapshot_seconds=pt))
    if owner_sha256(owner)!=before:raise RuntimeError("read-only native state changed")
    # Real new native write invalidates snapshot, no stale live permit.
    out=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
    h.store_episode(out.ec,out.dg,out.ca3,error=.2,uncertainty=.3,context=h._context_ema)
    if still_current(d,snap):raise RuntimeError("new native write not detected")
    return dict(seed=seed,requested=n,actual_dht=len(snap.records),native_local_ticks=n+1,replay_rows_before_new=n if n<=h.max_episodes else h.max_episodes,
        logical_packed_bytes=snap.logical_bytes(),compile_seconds=compile_time,current_validation_seconds=validation_time,stale_rejected=True,rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(1031,256),run(1033,1024)];rows=[row for r in runs for row in r.pop("rows")]
    summary={}
    for n in (256,1024):
        for noise in (0.,.10,.35):
            v=[r for r in rows if r["n"]==n and r["noise"]==noise]
            summary[f"{n}:{noise}"]=dict(n=len(v),native_top1=sum(bool(r["native_ids"]) and r["native_ids"][0]==r["target"] for r in v),full_top1=sum(bool(r["full_ids"]) and r["full_ids"][0]==r["target"] for r in v),
                native_top5=sum(r["target"] in r["native_ids"] for r in v),full_top5=sum(r["target"] in r["full_ids"] for r in v),
                native_mean_records=statistics.mean(r["native_records"] for r in v),full_mean_records=statistics.mean(r["full_records"] for r in v),
                native_median_seconds=statistics.median(r["native_seconds"] for r in v),scalar_checked_median_seconds=statistics.median(r["scalar_checked_seconds"] for r in v),
                packed_unchecked_median_seconds=statistics.median(r["packed_snapshot_seconds"] for r in v))
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(dict(runs=runs,rows=rows,release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(dict(runs=runs,metrics=summary),indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
