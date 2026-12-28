#!/usr/bin/env python3
"""Actual native complete top-k bound and strict partial-shard candidate pruning."""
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
from ziwago.research.certified_dht_topk import retrieve_certified_window
from ziwago.research.hybrid_posting_dht_scan import compile_window,retrieve_window
from ziwago.research.packed_dht_scan import build as packed_build,retrieve as packed_retrieve,scalar_oracle
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(streams,seed,target=512,query_count=384,window_count=4):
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
    ix=DeltaPostingDHT(d,hybrid=True,reuse_immutable_receipt=True)
    pos=cursor
    for wi in range(4):
        if wi:
            before=set(d.episodes_vsa);added=0
            while added<4:
                name,i,p=seq[pos];pos+=1;out=h.step(p[None],ach=.7,adenosine=.1,learn=False);mutation_ticks+=1
                if i%3==0 and p.count_nonzero() and h.store_episode(out.ec,out.dg,out.ca3,error=.3,uncertainty=.3,context=h._context_ema):added+=1;mutation_writes+=1
            after=set(d.episodes_vsa);ix.refresh(added=tuple(sorted(after-before)),removed=tuple(sorted(before-after)))
        queries=[z[2] for z in fresh[wi*query_count//4:(wi+1)*query_count//4]]
        for k in (1,5):
            t=time.perf_counter_ns();base=ix.retrieve_window(queries,top_k=k);base_ns=time.perf_counter_ns()-t
            for prefix in (1,2,d.n_shards-1):
                t=time.perf_counter_ns();a,rr=retrieve_certified_window(ix,queries,prefix_count=prefix,top_k=k);ns=time.perf_counter_ns()-t
                if a!=base:raise RuntimeError("actual complete prefix certificate mismatch")
                for j in range(0,len(queries),8):
                    ref=scalar_oracle(d,queries[j],top_k=k)
                    if any(a[j][u]!=v for u,v in ref.items()):raise RuntimeError("actual independent scalar mismatch")
                records.append(dict(window=wi,k=k,prefix=prefix,queries=len(queries),base_ns=base_ns,certified_ns=ns,pruned=sum(z["pruned"] for z in rr),evaluated=sum(z["evaluated"] for z in rr),resident_query_pairs=sum(z["residents"] for z in rr),strict_prune=sum(z["pruned"]>0 for z in rr)))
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
    r=run(streams,4463,query_count=a.query_count,window_count=a.windows);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"summary.json").write_text(json.dumps(r,indent=2)+"\n");print(r)
if __name__=="__main__":main()
