#!/usr/bin/env python3
"""V45 fused initial value scan and receipt capture on fresh native main."""
from __future__ import annotations
import argparse,json,sys,time,statistics
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.packed_dht_scan import build,retrieve as packed_retrieve,scalar_oracle
from ziwago.research.vector_dht_scan import compile_dht,current,retrieve
from ziwago.research.native_revision import owner_sha256
from ziwago.research.dht_read_window import prepare, current as identity_current, compile_window

@torch.no_grad()
def run(seed,n,evict=64):
    g=torch.Generator().manual_seed(seed)
    owner=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=seed);h=owner.episodic
    d=h.vsa_dht;d.shard_capacity=n;inventory=[];clusters=torch.randn(32,32,generator=g)
    for i in range(n+evict):
        x=clusters[i%32][None]+.5*torch.randn(1,32,generator=g)
        tick=h.tick_n;out=h.step(x,ach=.7,adenosine=.1,learn=False)
        if h.tick_n!=tick+1:raise RuntimeError("native clock mismatch")
        context=h._context_ema.clone();ep=d.next_ep_id
        if not h.store_episode(out.ec,out.dg,out.ca3,error=.1+(i%7)*.15,uncertainty=.3,context=context):raise RuntimeError("native episode write refused")
        inventory.append((ep,out.ec.clone(),out.dg.clone(),out.ca3.clone(),context))
    if len(d.episodes_vsa)!=n or any(e in d.episodes_vsa for e in range(evict)):raise RuntimeError("native eviction mismatch")
    before=owner_sha256(owner)
    t=time.perf_counter();snap=compile_dht(d);compile_time=time.perf_counter()-t
    packed=build(d)
    t=time.perf_counter();assert current(d,snap);start_validation=time.perf_counter()-t
    t=time.perf_counter();window=prepare(d,snap);prepare_time=time.perf_counter()-t
    t=time.perf_counter();assert identity_current(d,window);fast_start=time.perf_counter()-t
    t=time.perf_counter();fused,fused_window=compile_window(d);fused_compile_seconds=time.perf_counter()-t
    if fused.receipt_sha256!=snap.receipt_sha256:raise RuntimeError("fused value receipt mismatch")
    rows=[]
    for i in torch.randperm(n,generator=g)[:32].tolist():
        ep,ec,dg,ca3,context=inventory[i+evict]
        for noise in (0.,.10,.35):
            if noise:
                e=ec+noise*torch.randn(ec.shape,generator=g)
                dg2=h.dg_code(e,track_usage=False);c=ca3+noise*torch.randn(ca3.shape,generator=g);ctx=context+noise*torch.randn(context.shape,generator=g)
                q=h.modality_codes(e,dg2,c,context=ctx)
            else:q=h.modality_codes(ec,dg,ca3,context=context)
            t=time.perf_counter();native=d.retrieve_multiprobe(q,ca1_mismatch=.3,top_k=5);nt=time.perf_counter()-t
            t=time.perf_counter();ref=scalar_oracle(d,q);st=time.perf_counter()-t
            t=time.perf_counter();old=packed_retrieve(packed,q);pt=time.perf_counter()-t
            t=time.perf_counter();vec=retrieve(snap,q);vt=time.perf_counter()-t
            fused_result=retrieve(fused,q)
            if fused_result!=vec or any(vec[k]!=v or old[k]!=v for k,v in ref.items()):raise RuntimeError("full-score parity mismatch")
            if any(e<evict for e in vec["top_episode_ids"]):raise RuntimeError("evicted identity returned")
            rows.append(dict(seed=seed,n=n,noise=noise,target=ep,native_ids=native["top_episode_ids"],full_ids=vec["top_episode_ids"],
                full_scores=vec["top_scores"],full_shard_hits=vec["top_shard_hits"],native_records=native["inspected_records"],full_records=vec["scored_shard_records"],
                native_seconds=nt,scalar_checked_seconds=st,packed_snapshot_seconds=pt,vector_snapshot_seconds=vt))
    t=time.perf_counter();assert current(d,snap);end_validation=time.perf_counter()-t
    t=time.perf_counter();assert identity_current(d,window);fast_end=time.perf_counter()-t
    t=time.perf_counter();assert identity_current(d,fused_window);fused_close=time.perf_counter()-t
    if owner_sha256(owner)!=before:raise RuntimeError("read-only native state changed")
    out=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
    h.store_episode(out.ec,out.dg,out.ca3,error=.2,uncertainty=.3,context=h._context_ema)
    if current(d,snap) or identity_current(d,window) or identity_current(d,fused_window):raise RuntimeError("new native write not detected")
    return dict(seed=seed,actual_dht=n,native_local_ticks=n+evict+1,evicted=evict,vector_bytes=snap.logical_bytes(),packed_logical_bytes=packed.logical_bytes(),
        compile_seconds=compile_time,start_validation_seconds=start_validation,end_validation_seconds=end_validation,identity_prepare_seconds=prepare_time,identity_start_seconds=fast_start,identity_end_seconds=fast_end,fused_compile_seconds=fused_compile_seconds,fused_close_seconds=fused_close,stale_rejected=True,rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(1063,1024),run(1069,4096)];rows=[row for r in runs for row in r.pop("rows")]
    summary={}
    for run_info in runs:
        n=run_info["actual_dht"];panel=[r for r in rows if r["n"]==n]
        total_native=sum(r["native_seconds"] for r in panel);total_vector=sum(r["vector_snapshot_seconds"] for r in panel)
        run_info["vector_total_query_seconds"]=total_vector;run_info["native_total_query_seconds"]=total_native
        run_info["vector_build_and_checked_window_seconds"]=total_vector+sum(run_info[k] for k in ("compile_seconds","start_validation_seconds","end_validation_seconds"))
        run_info["vector_identity_checked_window_seconds"]=total_vector+sum(run_info[k] for k in ("compile_seconds","identity_prepare_seconds","identity_start_seconds","identity_end_seconds"))
        run_info["vector_fused_checked_window_seconds"]=total_vector+run_info["fused_compile_seconds"]+run_info["fused_close_seconds"]
        for noise in (0.,.10,.35):
            v=[r for r in panel if r["noise"]==noise]
            summary[f"{n}:{noise}"]=dict(n=len(v),native_top1=sum(bool(r["native_ids"]) and r["native_ids"][0]==r["target"] for r in v),full_top1=sum(bool(r["full_ids"]) and r["full_ids"][0]==r["target"] for r in v),
                native_top5=sum(r["target"] in r["native_ids"] for r in v),full_top5=sum(r["target"] in r["full_ids"] for r in v),
                native_mean_records=statistics.mean(r["native_records"] for r in v),full_mean_records=statistics.mean(r["full_records"] for r in v),
                **{k:statistics.median(r[k] for r in v) for k in ("native_seconds","scalar_checked_seconds","packed_snapshot_seconds","vector_snapshot_seconds")})
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(dict(runs=runs,rows=rows,release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(dict(runs=runs,metrics=summary),indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
