#!/usr/bin/env python3
"""Actual frozen source-only DHT window dispatch on new native owner."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time,random
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_sparse_eligibility_receipt as vis
from tools.probes import deep_research_v_shd_sparse_eligibility_receipt as aud
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.research.delta_posting_dht import DeltaPostingDHT
from ziwago.research.batched_delta_posting import retrieve_batched_window,retrieve_deduplicated_window
from ziwago.research.dht_window_dispatch import calibrate_source_dispatch,retrieve_dispatched_window
from dataclasses import asdict
from ziwago.research.hybrid_posting_dht_scan import compile_window,retrieve_window
from ziwago.research.packed_dht_scan import build as packed_build,retrieve as packed_retrieve,scalar_oracle
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(streams,seed,policy,target=512,query_count=384,window_count=4):
    if query_count<96 or query_count%96 or query_count%window_count or window_count<2:raise ValueError("fixed query/window grid")
    width=streams[0][1].shape[1];cfg=HippocampusCfg(n_ec=width,n_dg=96,n_ca3=64)
    owner=DualHippocampus(cfg,input_dim=width,seed=seed);h=owner.episodic;d=h.vsa_dht;d.shard_capacity=target
    seq=[(name,i,p) for name,x in streams for i,p in enumerate(x)]
    ticks=writes=0;cursor=0
    for j,(name,i,p) in enumerate(seq):
        out=h.step(p[None],ach=.7,adenosine=.1,learn=False);ticks+=1
        if i%3==0 and p.count_nonzero() and h.store_episode(out.ec,out.dg,out.ca3,error=.3,uncertainty=.3,context=h._context_ema):writes+=1
        if len(d.episodes_vsa)==target:cursor=j+1;break
    if len(d.episodes_vsa)!=target:raise RuntimeError("actual capacity")
    initial=export_runtime_tree(owner);anchor=data_sha256(initial)
    # Independent actual physical receiver acquisitions, one real query per
    # nonzero source tick. Query code identities can naturally collide.
    recv=DualHippocampus(cfg,input_dim=width,seed=seed).episodic;fresh=[];recv_ticks=0
    for name,i,p in seq:
        out=recv.step(p[None],ach=.7,adenosine=.1,learn=False);recv_ticks+=1
        if p.count_nonzero():fresh.append((name,i,recv.modality_codes(out.ec,out.dg,out.ca3,context=recv._context_ema)))
        if len(fresh)>=query_count:break
    if len(fresh)!=query_count:raise RuntimeError("actual distinct source query identities insufficient")
    records=[];mutation_ticks=mutation_writes=0
    for copies in (1,2,4,8):
        repeat=copies>1;panel=fresh[:query_count//copies]*copies;random.Random(seed+copies).shuffle(panel)
        for windows in (1,window_count):
            load_runtime_tree(owner,initial,_reuse_current_tensors=True,_remove_missing_attributes=True)
            if data_sha256(export_runtime_tree(owner))!=anchor:raise RuntimeError("actual rollback before window")
            h=owner.episodic;d=h.vsa_dht
            t=time.perf_counter_ns();delta=DeltaPostingDHT(d,hybrid=True,reuse_immutable_receipt=True);init_ns=time.perf_counter_ns()-t
            pos=cursor;rows=[];size=query_count//windows
            for wi in range(windows):
                refresh_ns=mut_ticks=mut_writes=0
                if wi:
                    before=set(d.episodes_vsa)
                    while mut_writes<4:
                        name,i,p=seq[pos];pos+=1;out=h.step(p[None],ach=.7,adenosine=.1,learn=False);mut_ticks+=1
                        if i%3==0 and p.count_nonzero() and h.store_episode(out.ec,out.dg,out.ca3,error=.3,uncertainty=.3,context=h._context_ema):mut_writes+=1
                    after=set(d.episodes_vsa)
                    if delta.fresh():raise RuntimeError("stale actual delta after writes")
                    t=time.perf_counter_ns();receipt=delta.refresh(added=tuple(sorted(after-before)),removed=tuple(sorted(before-after)));refresh_ns=time.perf_counter_ns()-t
                    if receipt["added"]!=4 or receipt["removed"]!=4:raise RuntimeError("actual mutation receipt mismatch")
                mutation_ticks+=mut_ticks;mutation_writes+=mut_writes
                queries=[z[2] for z in panel[wi*size:(wi+1)*size]];order=["delta","scalar_dedup","dedup","dispatch","hybrid","native"];random.Random(seed+wi).shuffle(order);ns={};res={}
                for arm in order:
                    t=time.perf_counter_ns()
                    if arm=="delta":res[arm]=delta.retrieve_window(queries)
                    elif arm=="scalar_dedup":res[arm]=retrieve_deduplicated_window(delta,queries)
                    elif arm=="dispatch":res[arm],dispatch_receipt=retrieve_dispatched_window(delta,queries,policy)
                    elif arm=="dedup":res[arm]=retrieve_batched_window(delta,queries,chunk=32,deduplicate=True)
                    elif arm=="hybrid":
                        ix,receipt=compile_window(d);res[arm]=retrieve_window(d,ix,receipt,queries)
                    elif arm=="packed":
                        ref=packed_build(d);res[arm]=[packed_retrieve(ref,q) for q in queries]
                    else:res[arm]=[d.retrieve_multiprobe(q,ca1_mismatch=.3,top_k=5) for q in queries]
                    ns[arm]=time.perf_counter_ns()-t
                keys=("top_episode_ids","top_scores","top_shard_hits")
                for a,b,c,e,f in zip(res["delta"],res["hybrid"],res["scalar_dedup"],res["dispatch"],res["dedup"],strict=True):
                    if any(a[k]!=b[k] or a[k]!=c[k] or a[k]!=e[k] or a[k]!=f[k] for k in keys):raise RuntimeError("actual current complete query mismatch")
                # Independent exact scalar native comparisons on predeclared
                # every eighth actual query, all complete methods above checked.
                for j in range(0,len(queries),8):
                    ref=scalar_oracle(d,queries[j])
                    if any(res["delta"][j][k]!=v for k,v in ref.items()):raise RuntimeError("actual direct scalar mismatch")
                rows.append(dict(window=wi,query_count=len(queries),distinct_codes=len(set(data_sha256(q) for q in queries)),refresh_ns=refresh_ns,mutation_ticks=mut_ticks,mutation_writes=mut_writes,method_ns=ns,dispatch=dispatch_receipt,exact_complete_matches=len(queries),scalar_checks=(len(queries)+7)//8))
            records.append(dict(repeated=repeat,copies=copies,windows=windows,unique_source_identities=len(set((str(x[0]),x[1]) for x in panel)),unique_code_hashes=len(set(data_sha256(x[2]) for x in panel)),init_delta_ns=init_ns,rows=rows,
                                total_delta_ns=init_ns+sum(r["refresh_ns"]+r["method_ns"]["delta"] for r in rows),total_dispatch_ns=init_ns+sum(r["refresh_ns"]+r["method_ns"]["dispatch"] for r in rows),total_dedup_ns=init_ns+sum(r["refresh_ns"]+r["method_ns"]["dedup"] for r in rows),total_hybrid_ns=sum(r["method_ns"]["hybrid"] for r in rows),total_scalar_dedup_ns=init_ns+sum(r["refresh_ns"]+r["method_ns"]["scalar_dedup"] for r in rows),total_native_ns=sum(r["method_ns"]["native"] for r in rows)))
    return dict(seed=seed,target=target,initial_native_ticks=ticks,initial_native_writes=writes,independent_query_native_ticks=recv_ticks,actual_mutation_ticks=mutation_ticks,actual_mutation_writes=mutation_writes,records=records,release_permitted=False)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");q.add_argument("--query-count",type=int,default=384);q.add_argument("--windows",type=int,default=4);a=q.parse_args()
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
    src=json.loads((ROOT/"reports/research/dedup_scalar_crossover_v377/summary.json").read_text());policy=calibrate_source_dispatch([z for r in src["records"] for z in r["rows"]]);r=run(streams,4471,policy,query_count=a.query_count,window_count=a.windows);r["frozen_policy"]=asdict(policy);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"summary.json").write_text(json.dumps(r,indent=2)+"\n");print(r)
if __name__=="__main__":main()
