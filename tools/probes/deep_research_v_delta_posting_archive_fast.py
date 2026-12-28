#!/usr/bin/env python3
"""Actual portable native posting archive with immutable receipt reuse and future writes."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time,resource
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_sparse_eligibility_receipt as vis
from tools.probes import deep_research_v_shd_sparse_eligibility_receipt as aud
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.research.delta_posting_dht import DeltaPostingDHT
from ziwago.research.delta_posting_archive import pack_archive,restore_archive
from ziwago.research.packed_dht_scan import scalar_oracle
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(streams,seed,target):
    width=streams[0][1].shape[1];owner=DualHippocampus(HippocampusCfg(n_ec=width,n_dg=96,n_ca3=64),input_dim=width,seed=seed);h=owner.episodic;d=h.vsa_dht;d.shard_capacity=target
    ticks=writes=0;qs=[];ix=None;rows=[]
    for name,x in streams:
        for tick,p in enumerate(x):
            out=h.step(p[None],ach=.7,adenosine=.1,learn=False);ticks+=1
            if tick%3 or not p.count_nonzero():continue
            old=set(d.episodes_vsa);ep=d.next_ep_id
            if not h.store_episode(out.ec,out.dg,out.ca3,error=.3,uncertainty=.3,context=h._context_ema):continue
            writes+=1;q=h.modality_codes(out.ec,out.dg,out.ca3,context=h._context_ema);qs.append(q)
            if ix is None and len(d.episodes_vsa)==target:
                ix=DeltaPostingDHT(d,hybrid=True);initial=export_runtime_tree(owner);anchor=data_sha256(initial);pre_queries=qs[-12:];pre=ix.retrieve_window(pre_queries);old_ids=tuple(sorted(d.episodes_vsa));t=time.perf_counter_ns();blob=pack_archive(ix);pack_ns=time.perf_counter_ns()-t;sha=hashlib.sha256(blob).hexdigest();t=time.perf_counter_ns();fast_blob=pack_archive(ix,reuse_immutable_receipt=True);fast_pack_ns=time.perf_counter_ns()-t
                if fast_blob!=blob:raise RuntimeError("actual archive bytes changed")
            elif ix is not None:
                new=set(d.episodes_vsa);ix.refresh(added=tuple(sorted(new-old)),removed=tuple(sorted(old-new)))
                now=ix.retrieve_window(qs[-12:])
                for code,r in zip(qs[-12:],now):
                    if any(r[k]!=v for k,v in scalar_oracle(d,code).items()):raise RuntimeError("actual revised native parity")
                rows.append(dict(ep=ep,old_evicted=list(old-new)))
                if len(rows)>=8:break
        if len(rows)>=8:break
    if len(rows)!=8:raise RuntimeError("insufficient actual source")
    try:restore_archive(d,blob,sha)
    except ValueError:pass
    else:raise RuntimeError("stale archive admitted to changed native owner")
    t=time.perf_counter_ns();load_runtime_tree(owner,initial,_reuse_current_tensors=True,_remove_missing_attributes=True);restore_ns=time.perf_counter_ns()-t
    if data_sha256(export_runtime_tree(owner))!=anchor:raise RuntimeError("actual native owner restore mismatch")
    d2=owner.episodic.vsa_dht
    if d2 is d:
        if ix.fresh():raise RuntimeError("stale revision accepted after native rollback")
        try:ix.retrieve_window(pre_queries)
        except ValueError:pass
        else:raise RuntimeError("stale query")
    else:
        # Owner replacement also invalidates the association; never use prior
        # index with a new owner, even if all contents equal.
        if ix.owner is d2:raise RuntimeError("unexpected identity alias")
    if tuple(sorted(d2.episodes_vsa))!=old_ids:raise RuntimeError("native restored address drift")
    t=time.perf_counter_ns();restored=DeltaPostingDHT(d2,hybrid=True);build_ns=time.perf_counter_ns()-t
    t=time.perf_counter_ns();portable=restore_archive(d2,blob,sha);archive_restore_ns=time.perf_counter_ns()-t
    if portable.storage()!=restored.storage():raise RuntimeError("restored archive storage parity")
    t=time.perf_counter_ns();fast=restore_archive(d2,blob,sha,reuse_immutable_receipt=True);fast_restore_ns=time.perf_counter_ns()-t
    post=restored.retrieve_window(pre_queries)
    if fast.retrieve_window(pre_queries)!=post:raise RuntimeError("actual fast restore mismatch")
    if portable.retrieve_window(pre_queries)!=post:raise RuntimeError("actual portable exact query mismatch")
    try:restore_archive(d2,blob+b"x",sha)
    except ValueError:pass
    else:raise RuntimeError("corrupted archive admitted")
    for code,a,b in zip(pre_queries,pre,post):
        if any(a[k]!=b[k] or b[k]!=v for k,v in scalar_oracle(d2,code).items()):raise RuntimeError("restored DHT score mismatch")
    # One independently executed real sourced event after native restore;
    # all three restored indexes must advance through the same actual write.
    h=owner.episodic;before=set(d2.episodes_vsa);out=h.step(p[None],ach=.7,adenosine=.1,learn=False)
    if not h.store_episode(out.ec,out.dg,out.ca3,error=.3,uncertainty=.3,context=h._context_ema):raise RuntimeError("actual future write refused")
    after=set(d2.episodes_vsa)
    for ind in (restored,portable,fast):
        if ind.fresh():raise RuntimeError("stale after future write")
        ind.refresh(added=tuple(sorted(after-before)),removed=tuple(sorted(before-after)))
    q=h.modality_codes(out.ec,out.dg,out.ca3,context=h._context_ema);ref=scalar_oracle(d2,q)
    if any(any(ind.retrieve_window([q])[0][k]!=v for k,v in ref.items()) for ind in (restored,portable,fast)):raise RuntimeError("actual future write parity")
    return dict(seed=seed,target=target,future_native_ticks=1,future_native_writes=1,fast_pack_ns=fast_pack_ns,fast_restore_ns=fast_restore_ns,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,actual_native_ticks=ticks,actual_native_writes=writes,mutation_receipts=rows,restore_ns=restore_ns,build_ns=build_ns,archive_pack_ns=pack_ns,archive_restore_ns=archive_restore_ns,archive_bytes=len(blob),index_bytes=portable.storage(),stale_archive_refused=True,corrupt_archive_refused=True,owner_replaced=d2 is not d,raw_owner_sha=anchor,restored_queries=len(post),stale_index_refused=True)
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
                if cropped:raise RuntimeError("cropped")
            else:
                raw=f.read(idx);x,rc=vis.event_bins(raw)
                if hashlib.sha256(raw).hexdigest()!=rec["sha256"] or rc["cropped"]:raise RuntimeError("source drift")
            if data_sha256(x)!=rec["input_sha256"]:raise RuntimeError("input drift")
            streams.append((idx,x))
    runs=[run(streams,4409,128),run(streams,4421,256),run(streams,4427,512)]
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);s=dict(runs=runs,release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
