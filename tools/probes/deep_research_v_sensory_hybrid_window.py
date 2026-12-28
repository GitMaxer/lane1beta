#!/usr/bin/env python3
"""Native DHT recorded actual public sensory streams and independent acquisition."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time,statistics
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_sparse_eligibility_receipt as vis
from tools.probes import deep_research_v_shd_sparse_eligibility_receipt as aud
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.packed_dht_scan import build as packed_build,retrieve as packed_retrieve,scalar_oracle
from ziwago.research.posting_dht_scan import build,retrieve,still_current
from ziwago.research.hybrid_posting_dht_scan import compile_index,retrieve as hybrid_retrieve,compile_window,retrieve_window
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.native_revision import owner_sha256
@torch.no_grad()
def run(streams,seed,target):
    width=streams[0][1].shape[1];cfg=HippocampusCfg(n_ec=width,n_dg=96,n_ca3=64)
    owner=DualHippocampus(cfg,input_dim=width,seed=seed);h=owner.episodic;d=h.vsa_dht
    g=torch.Generator().manual_seed(seed);inv=[];ticks=0;selected={}
    for name,x in streams:
        for tick,p in enumerate(x):
            q=h.step(p[None],ach=.7,adenosine=.1,learn=False);ticks+=1
            if tick%3 or not p.count_nonzero():continue
            ep=d.next_ep_id
            if h.store_episode(q.ec,q.dg,q.ca3,error=.3+(tick%7)*.07,uncertainty=.3,context=h._context_ema):
                if ep not in d.episodes_vsa:raise RuntimeError("actual native owner receipt")
                inv.append((name,tick,ep,h.modality_codes(q.ec,q.dg,q.ca3,context=h._context_ema)))
            if len(inv)>=target:break
        if len(inv)>=target:break
    if len(inv)<target:raise RuntimeError(f"insufficient actual native episodes {len(inv)}")
    if len(d.episodes_vsa)!=target:raise RuntimeError("actual DHT residency mismatch")
    eligible=[inv[i] for i in torch.randperm(len(inv),generator=g)[:32].tolist()];eligible.sort(key=lambda t:(str(t[0]),t[1]));selected={(n,t):(ep,q) for n,t,ep,q in eligible}
    before=owner_sha256(owner);t=time.perf_counter_ns();snap=build(d);compile_ns=time.perf_counter_ns()-t
    t=time.perf_counter_ns();packed=packed_build(d);packed_ns=time.perf_counter_ns()-t
    t=time.perf_counter_ns();hybrid=compile_index(d);hybrid_compile_ns=time.perf_counter_ns()-t
    t=time.perf_counter_ns();assert still_current(d,hybrid.snapshot);validation_ns=time.perf_counter_ns()-t
    rows=[];queries=[]
    def evaluate(name,tick,ep,kind,q):
        queries.append(q)
        # Actual native stock search, exact current receipt oracle, exact packed and posting.
        st=time.perf_counter_ns();native=d.retrieve_multiprobe(q,ca1_mismatch=.3,top_k=5);nt=time.perf_counter_ns()-st
        st=time.perf_counter_ns();p=packed_retrieve(packed,q);pt=time.perf_counter_ns()-st
        st=time.perf_counter_ns();z=retrieve(snap,q);zt=time.perf_counter_ns()-st
        st=time.perf_counter_ns();hy=hybrid_retrieve(hybrid,q);ht=time.perf_counter_ns()-st
        ref=scalar_oracle(d,q)
        if any(z[k]!=v or p[k]!=v or hy[k]!=v for k,v in ref.items()):raise RuntimeError("actual native score index mismatch")
        rows.append(dict(index=name,tick=tick,episode=ep,kind=kind,native_ids=native["top_episode_ids"],full_ids=z["top_episode_ids"],scores=z["top_scores"],shard_hits=z["top_shard_hits"],native_records=native["inspected_records"],posting_hits=z["posting_hits_read"],native_ns=nt,packed_ns=pt,posting_ns=zt,hybrid_ns=ht,hybrid_payload_read=hy["posting_payload_read"]))
    for name,tick,ep,q in eligible:evaluate(name,tick,ep,"stored",q)
    for kind in ("reacquired","dropout"):
        recv=DualHippocampus(cfg,input_dim=width,seed=seed).episodic;rg=torch.Generator().manual_seed(seed+7);last=ticks;seen=0
        for name,x in streams:
            drop=torch.randperm(width,generator=rg)[:2]
            for tick,p in enumerate(x):
                x2=p.clone()
                if kind=="dropout":x2[drop]=0.
                q=recv.step(x2[None],ach=.7,adenosine=.1,learn=False);seen+=1
                if (name,tick) in selected:
                    ep,_=selected[name,tick];evaluate(name,tick,ep,kind,recv.modality_codes(q.ec,q.dg,q.ca3,context=recv._context_ema))
                if seen==last:break
            if seen==last:break
        if seen!=ticks:raise RuntimeError("native source exposure clock drift")
    # Whole read windows, randomized within-owner method order; first
    # warmup discarded. Hybrid includes initial compile + start/end checks.
    import random
    timings={k:[] for k in ("native","hybrid_window","packed_checked")}
    for trial in range(7):
        order=list(timings);random.Random(seed+trial).shuffle(order)
        for method in order:
            st=time.perf_counter_ns()
            if method=="native":
                out=[d.retrieve_multiprobe(q,ca1_mismatch=.3,top_k=5) for q in queries]
            elif method=="hybrid_window":
                ix,receipt=compile_window(d);out=retrieve_window(d,ix,receipt,queries)
            else:
                p=packed_build(d);out=[packed_retrieve(p,q) for q in queries]
                if not still_current(d,p):raise RuntimeError("stale packed window")
            elapsed=time.perf_counter_ns()-st
            if trial:timings[method].append(elapsed)
            if method!="native" and any(v["top_episode_ids"]!=r["full_ids"] or v["top_scores"]!=r["scores"] or v["top_shard_hits"]!=r["shard_hits"] for v,r in zip(out,rows)):raise RuntimeError("actual complete window mismatch")
    if owner_sha256(owner)!=before:raise RuntimeError("read-only native state changed")
    out=h.step(streams[0][1][0][None],ach=.7,adenosine=.1,learn=False)
    h.store_episode(out.ec,out.dg,out.ca3,error=.6,uncertainty=.3,context=h._context_ema)
    if still_current(d,hybrid.snapshot):raise RuntimeError("stale posting snapshot accepted")
    return dict(seed=seed,target=target,actual_native_ticks=3*ticks+1,compile_ns=compile_ns,packed_compile_ns=packed_ns,validation_ns=validation_ns,posting_bytes=snap.logical_bytes,packed_bytes=packed.logical_bytes(),hybrid_bytes=hybrid.payload_bytes,hybrid_compile_ns=hybrid_compile_ns,window_trials=timings,window_median_ns={k:statistics.median(v) for k,v in timings.items()},sparse_keys=hybrid.sparse_keys,bitset_keys=hybrid.bitset_keys,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");a=q.parse_args()
    torch.set_num_threads(1);prior=json.loads(a.matched_inventory.read_text());m=(aud if a.acoustic else vis).manifest(a.assets)
    if m!=prior["asset_hashes"]:raise RuntimeError("asset drift")
    if a.acoustic:
        import h5py
        file=h5py.File(a.assets/"shd_train.h5","r")
    else:file=zipfile.ZipFile(a.assets/"Train.zip")
    streams=[]
    with file as f:
        for rec in prior["inventory"]:
            idx=rec["index"]
            if a.acoustic:
                x,total,cropped=aud.event_bins(f["spikes/times"][idx],f["spikes/units"][idx])
                if cropped:raise RuntimeError("cropped source")
            else:
                raw=f.read(idx);x,rc=vis.event_bins(raw)
                if hashlib.sha256(raw).hexdigest()!=rec["sha256"] or rc["cropped"]:raise RuntimeError("raw drift")
            if data_sha256(x)!=rec["input_sha256"]:raise RuntimeError("source drift")
            streams.append((idx,x))
    runs=[run(streams,4303,256),run(streams,4307,512)]
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(dict(runs=runs,matched_inventory=str(a.matched_inventory),release_permitted=False),indent=2)+"\n")
    groups={}
    for r in runs:
        for kind in ("stored","reacquired","dropout"):
            v=[x for x in r["rows"] if x["kind"]==kind];groups[f'{r["target"]}:{kind}']=dict(n=len(v),native_top5=sum(x["episode"] in x["native_ids"] for x in v),full_top5=sum(x["episode"] in x["full_ids"] for x in v),native_median_ns=statistics.median(x["native_ns"] for x in v),packed_median_ns=statistics.median(x["packed_ns"] for x in v),posting_median_ns=statistics.median(x["posting_ns"] for x in v),posting_hits=sum(x["posting_hits"] for x in v),hybrid_median_ns=statistics.median(x["hybrid_ns"] for x in v),hybrid_payload_read=sum(x["hybrid_payload_read"] for x in v))
    s=dict(groups=groups,runs=[{k:v for k,v in r.items() if k!="rows"} for r in runs],release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
