#!/usr/bin/env python3
"""Actual public acoustic native DHT store/evict/retract and exact version window."""
from __future__ import annotations
import argparse,hashlib,json,random,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.cam_research.cam_dht_tuple_intern import logical_owner_sha256,intern_native_dht_codes

INDICES=(51,827,1601,42,101,228,555,786,1030,1331,1850);DIM=64;BINS=96

def data(path):
    import h5py
    out=[]
    with h5py.File(path,'r') as f:
        for idx in INDICES:
            ts=np.asarray(f['spikes/times'][idx]);units=np.asarray(f['spikes/units'][idx])
            if not (np.all((ts>=0)&(ts<1.6)) and np.all((units>=0)&(units<700))):raise ValueError('record domain; no crop')
            grid=np.zeros((BINS,DIM),dtype=np.int32);np.add.at(grid,(np.floor(ts*BINS/1.6).astype(int),units.astype(int)*DIM//700),1);x=torch.from_numpy(np.log1p(grid).astype(np.float32)).clamp(0,.7)
            out.append((idx,x,data_sha256((torch.as_tensor(ts),torch.as_tensor(units))),len(ts)))
    return out

def oracle(d,code,k=5):
    out=[]
    for eid,(_,sal) in d.episodes_vsa.items():
        score=0.;hits=0
        for i,(query,source) in enumerate(zip(code,d.episode_slot_codes[eid],strict=True)):
            sim=d.block_similarity(query,source,sparse_activity=i==1)
            if sim>=.25:score+=sim*(1.+.05*sal);hits+=1
        if hits:out.append((eid,score,hits))
    return tuple(sorted(out,key=lambda a:(-a[1],a[0]))[:k])

def same_owner_state(d):return data_sha256(export_runtime_tree(d))

def fail(fn,needle):
    try:fn()
    except ValueError as exc:
        if needle not in str(exc):raise
    else:raise RuntimeError('invalid native query accepted')


def benchmark(w,d,queries,rev,rng):
    selected=tuple(queries[-12:]);repeats=selected[:6]*4;work=[]
    for name,q in [('recent',selected),('repeated',repeats)]:
        a=list(q);rng.shuffle(a);q=tuple(a);elapsed={'packed':[],'dedup':[],'scalar':[]};answers={};scored={}
        for rep in range(3):
            methods=['packed','dedup','scalar'];rng.shuffle(methods)
            for method in methods:
                t=time.perf_counter_ns()
                if method=='scalar':
                    # Equivalent current-window pre/post guards, independent
                    # native scalar recomputation; no receipt/normalization cost.
                    assert w.current(d,rev);result=tuple(oracle(d,q0) for q0 in q);assert w.current(d,rev);count=len(q)*len(w.resident_ids)
                else:
                    r=w.query_window(d,q,expected_revision=rev,deduplicate=method=='dedup');result=tuple(x.hits for x in r.receipts);count=r.scored_residents
                elapsed[method].append(time.perf_counter_ns()-t);answers[method]=result;scored[method]=count
            assert answers['packed']==answers['dedup']==answers['scalar']
        work.append(dict(workload=name,query_count=len(q),unique=len(set(tuple(tuple(c) for c in z) for z in q)),timing_ns=elapsed,scored_residents=scored))
    return work

@torch.no_grad()
def run(streams,capacity,seed):
    h=DualHippocampus(HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64),input_dim=DIM,seed=seed).episodic;d=h.vsa_dht;d.shard_capacity=capacity;scope=data_sha256(('v586-shd-dht',capacity,seed,tuple((i,r) for i,_,r,_ in streams)))
    w=VersionedExactDHT(d,scope=scope,quiescent=True);queries=[];previous=None;rows=[];bench=[];rng=random.Random(seed);ticks=writes=evicts=refusals=verified=0
    def compare_and_revision(added,removed,event,old,qq):
        nonlocal refusals,verified,previous
        before=same_owner_state(d);assert not w.current(d,old)
        fail(lambda:w.query(d,qq,expected_revision=old),'stale');refusals+=1
        t=time.perf_counter_ns();rev=w.refresh(d,expected_revision=old,added=added,removed=removed);refresh_ns=time.perf_counter_ns()-t
        assert state_after_read()==before
        if previous is not None:fail(lambda:w.validate_receipt(d,*previous),'stale');refusals+=1
        q=tuple(queries[-8:]);r=w.query_window(d,q,expected_revision=rev,deduplicate=True)
        for code,receipt in zip(q,r.receipts,strict=True):
            assert receipt.hits==oracle(d,code) and not receipt.execution_permitted;verified+=1
            assert all(hit[0] in d.episodes_vsa for hit in receipt.hits)
            assert not any(hit[0] in removed for hit in receipt.hits)
        assert state_after_read()==before
        previous=(q[-1],r.receipts[-1]);rows.append(dict(event=event,added=added,removed=removed,revision=rev,allocator=d.next_ep_id,residents=len(d.episodes_vsa),refresh_ns=refresh_ns,queries=len(q),last_hits=r.receipts[-1].hits,last_query_sha256=r.receipts[-1].query_sha256,index_estimate_bytes=w.index_estimate_bytes))
    def state_after_read():return same_owner_state(d)
    exhausted=False
    for idx,x,raw,total in streams:
        for i,p in enumerate(x):
            u=h.step(p[None],ach=.7,adenosine=.1,learn=False);ticks+=1
            if i%2 or not p.count_nonzero():continue
            old=w.revision;ids=set(d.episodes_vsa);ep=d.next_ep_id
            if not h.store_episode(u.ec,u.dg,u.ca3,error=.3+(i%7)*.07,uncertainty=.3,context=h._context_ema):continue
            writes+=1;assert ep in d.episodes_vsa;after=set(d.episodes_vsa);removed=tuple(sorted(ids-after));evicts+=len(removed);qq=h.modality_codes(u.ec,u.dg,u.ca3,context=h._context_ema);queries.append(qq)
            compare_and_revision(tuple(sorted(after-ids)),removed,'native_write_evict' if removed else 'native_append',old,qq)
            if len(d.episodes_vsa)==capacity and writes in (capacity,capacity+12,capacity+24):
                b=benchmark(w,d,queries,w.revision,rng);bench.extend(dict(writes=writes,**z) for z in b)
            if writes>=capacity+24:exhausted=True;break
        if exhausted:break
    if writes<capacity+24:raise RuntimeError('insufficient actual public-source writes')
    # Explicit DHT retraction of a current episode (not deletion of the
    # separate native replay payload or a semantic fact assertion).
    e=min(d.episodes_vsa);old=w.revision;d._evict_episode(e);compare_and_revision((),(e,),'explicit_native_retraction',old,queries[-1]);assert e not in d.episodes_vsa
    # Release every window's native aliases before the already-admitted
    # quiescent compactor. An old diagnostic query receipt holds only data.
    old=w.revision;receipt=w.query(d,queries[-1],expected_revision=old);digest=logical_owner_sha256(d);w.close(d,expected_revision=old)
    intern_native_dht_codes(d,expected_sha256=digest,disposable=True,quiescent=True);assert logical_owner_sha256(d)==digest
    w=VersionedExactDHT(d,scope=scope,quiescent=True);new=w.revision;assert new!=old and w.query(d,queries[-1],expected_revision=new).hits==receipt.hits;fail(lambda:w.validate_receipt(d,queries[-1],receipt),'stale');refusals+=1
    foreign=load_runtime_tree(None,export_runtime_tree(d),_remove_missing_attributes=True);assert same_owner_state(foreign)==same_owner_state(d);fail(lambda:w.query(foreign,queries[-1],expected_revision=new),'stale');refusals+=1
    # A subsequent actual native physical input after close/compact/reopen.
    p=streams[-1][1][17];u=h.step(p[None],ach=.7,adenosine=.1,learn=False);ticks+=1;ids=set(d.episodes_vsa);ep=d.next_ep_id;old=w.revision
    assert h.store_episode(u.ec,u.dg,u.ca3,error=.75,uncertainty=.3,context=h._context_ema);writes+=1;after=set(d.episodes_vsa);qq=h.modality_codes(u.ec,u.dg,u.ca3,context=h._context_ema);queries.append(qq);removed=tuple(sorted(ids-after));evicts+=len(removed);compare_and_revision(tuple(sorted(after-ids)),removed,'post_compaction_native_write',old,qq);assert ep in d.episodes_vsa
    return dict(capacity=capacity,seed=seed,scope=scope,ticks=ticks,writes=writes,automatic_evictions=evicts,explicit_retractions=1,verified_actual_query_rows=verified,stale_or_foreign_refusals=refusals,compaction_equal_logical_state=True,post_compaction_actual_write=True,rows=rows,benchmarks=bench,execution_permitted=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);streams=data(a.asset);runs=[]
    for cap,seed in [(32,5861),(64,5863)]:
        runs.append(run(streams,cap,seed));print('verified capacity',cap,'writes',runs[-1]['writes'],flush=True)
    with a.asset.open('rb') as f:asset_sha=hashlib.file_digest(f,'sha256').hexdigest()
    a.out.write_text(json.dumps(dict(native_main='0a8d6dcdc1cdc72f187ac3b916e3bac7499c84ed',asset_sha256=asset_sha,source=[dict(index=i,raw_sha256=r,input_sha256=data_sha256(x),events=n) for i,x,r,n in streams],runs=runs,release_permitted=False),indent=2)+'\n')
if __name__=='__main__':main()
