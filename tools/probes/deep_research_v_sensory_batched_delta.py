#!/usr/bin/env python3
"""Actual native DHT stores/evictions/retractions with exact fixed-slot delta index."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time,statistics
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_sparse_eligibility_receipt as vis
from tools.probes import deep_research_v_shd_sparse_eligibility_receipt as aud
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.packed_dht_scan import scalar_oracle
from ziwago.research.hybrid_posting_dht_scan import compile_window,retrieve_window
from ziwago.research.delta_posting_dht import DeltaPostingDHT
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(streams,seed,target,hybrid=False,batch=1):
    width=streams[0][1].shape[1];h=DualHippocampus(HippocampusCfg(n_ec=width,n_dg=96,n_ca3=64),input_dim=width,seed=seed).episodic;d=h.vsa_dht;d.shard_capacity=target
    ticks=writes=refusals=0;rows=[];queries=[];ix=None;pending=[];window_before=None;stale_mid=0
    def check(kind,added,removed):
        nonlocal refusals
        if ix.fresh():raise RuntimeError("actual native mutation not detected")
        prior=dict(slots=ix.slots.copy(),receipt=ix.receipt.receipt_sha256)
        try:ix.refresh(added=(),removed=())
        except ValueError:refusals+=1
        else:raise RuntimeError("empty delta accepted")
        if ix.slots!=prior["slots"] or ix.receipt.receipt_sha256!=prior["receipt"]:raise RuntimeError("non-atomic rejection")
        t=time.perf_counter_ns();r=ix.refresh(added=added,removed=removed);delta_ns=time.perf_counter_ns()-t
        t=time.perf_counter_ns();full,receipt=compile_window(d);full_ns=time.perf_counter_ns()-t
        # Actual query receipts from current/earlier source; no forced candidate.
        q=queries[-12:]
        t=time.perf_counter_ns();a=ix.retrieve_window(q);delta_query_ns=time.perf_counter_ns()-t
        t=time.perf_counter_ns();b=retrieve_window(d,full,receipt,q);full_query_ns=time.perf_counter_ns()-t
        for code,u,v in zip(q,a,b,strict=True):
            ref=scalar_oracle(d,code)
            if any(u[k]!=z or v[k]!=z for k,z in ref.items()):raise RuntimeError("actual current delta index mismatch")
        rows.append(dict(kind=kind,delta_ns=delta_ns,full_ns=full_ns,delta_query_ns=delta_query_ns,full_query_ns=full_query_ns,queries=len(q),full_storage=full.payload_bytes,**r))
    for name,x in streams:
        for tick,p in enumerate(x):
            out=h.step(p[None],ach=.7,adenosine=.1,learn=False);ticks+=1
            if tick%3 or not p.count_nonzero():continue
            if ix is not None:before=set(d.episodes_vsa)
            ep=d.next_ep_id
            if not h.store_episode(out.ec,out.dg,out.ca3,error=.3+(tick%7)*.07,uncertainty=.3,context=h._context_ema):continue
            writes+=1
            if ep not in d.episodes_vsa:raise RuntimeError("native write missing")
            q=h.modality_codes(out.ec,out.dg,out.ca3,context=h._context_ema);queries.append(q)
            if ix is None and len(d.episodes_vsa)==target:
                start=time.perf_counter_ns();ix=DeltaPostingDHT(d,hybrid=hybrid);init_ns=time.perf_counter_ns()-start;window_before=set(d.episodes_vsa)
            elif ix is not None:
                after=set(d.episodes_vsa);add=tuple(sorted(after-before));remove=tuple(sorted(before-after))
                if add!=(ep,) or len(remove)!=1:raise RuntimeError("expected actual native own capacity eviction")
                pending.append(ep)
                if len(pending)<batch:
                    if ix.fresh():raise RuntimeError("mid-batch stale index accepted")
                    stale_mid+=1
                else:
                    check("native_store_evict",tuple(sorted(after-window_before)),tuple(sorted(window_before-after)));window_before=after;pending=[]
                if len(rows)>=24//batch:break
        if len(rows)>=24//batch:break
    if len(rows)!=24//batch:raise RuntimeError("insufficient actual source")
    # Explicit native retraction; refill on independent native input.
    ep=min(d.episodes_vsa);d._evict_episode(ep);check("native_retract",(),(ep,))
    # Out-of-scope value-identical survivor replacement conservatively refuses.
    eid=min(d.episodes_vsa);live=d.episodes_vsa[eid];d.episodes_vsa[eid]=tuple([live[0],live[1]])
    if ix.fresh():raise RuntimeError("unknown survivor mutation not detected")
    try:ix.refresh(added=(),removed=())
    except ValueError:refusals+=1
    else:raise RuntimeError("unknown survivor replacement admitted")
    return dict(seed=seed,target=target,batch=batch,stale_mid=stale_mid,actual_native_ticks=ticks,actual_native_writes=writes,init_ns=init_ns,refusals=refusals,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");q.add_argument("--hybrid",action="store_true");a=q.parse_args()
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
    runs=[run(streams,seed,target,True,batch) for target,seed in ((256,4303),(512,4307)) for batch in (1,4,8)]
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(dict(runs=runs,matched_inventory=str(a.matched_inventory),release_permitted=False),indent=2)+"\n")
    groups={}
    for r in runs:
        v=[x for x in r["rows"] if x["kind"]=="native_store_evict"]
        groups[f'{r["target"]}:{r["batch"]}']=dict(updates=len(v),native_mutations=sum(x["added"]+x["removed"] for x in v),sum_delta_ns=sum(x["delta_ns"] for x in v),sum_full_ns=sum(x["full_ns"] for x in v),stale_mid=r["stale_mid"],queries=sum(x["queries"] for x in r["rows"]),delta_median_ns=statistics.median(x["delta_ns"] for x in v),full_median_ns=statistics.median(x["full_ns"] for x in v),delta_query_median_ns=statistics.median(x["delta_query_ns"] for x in v),full_query_median_ns=statistics.median(x["full_query_ns"] for x in v),delta_bytes=statistics.median(x["storage"] for x in v),full_bytes=statistics.median(x["full_storage"] for x in v),changed_keys=statistics.median(x["changed_keys"] for x in v),refusals=r["refusals"])
    s=dict(hybrid=True,groups=groups,runs=[{k:v for k,v in r.items() if k!="rows"} for r in runs],release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
