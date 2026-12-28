#!/usr/bin/env python3
"""Independent producer and guarded receiver on real public SHD events, current main."""
from __future__ import annotations
import argparse,json,os,random,statistics,sys,time
from pathlib import Path
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.owner_archive_p1_incremental import source,make,step,morph,asset_sha,DIM,WIDTH
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.owner_source_identity import runtime_source_sha256
from tools.probes.deep_research.owner_archive.streaming_owner_history import open_owner_archive
from tools.probes.deep_research.owner_archive.durable_owner_history import publish_atomic,sha,take_file
from tools.probes.deep_research.owner_archive import owner_restore_contract as guard


def head(s):return data_sha256(export_runtime_tree(s))
def state(s):return head(s),guard.tensor_layout_sha256(export_runtime_tree(s)),vars(s),s.mask,s.cfg

def unchanged(s,old):
    now=state(s);assert now[:2]==old[:2] and now[2] is old[2] and now[3] is old[3] and now[4] is old[4]

@torch.no_grad()
def produce(asset,work):
    records=[];runtime_pin=runtime_source_sha256()
    for ordinal,(idx,x,raw,events) in enumerate(source(asset)):
        seed=5811+ordinal;a=make(seed);run=data_sha256(('v581-public-shd',idx,seed,raw,head(a)))
        ses={k:open_owner_archive(a,run,split=k=='split',max_delta_depth=3,exact_receipt_each_append=False) for k in ('full','split')};scope=ses['full'].scope
        assert ses['split'].scope==scope
        frame=[];layouts=[];nexts=[];topo=[]
        for i,p in enumerate(x):
            if i==12:topo=morph(a,seed+7)
            before=export_runtime_tree(a);frame.append(data_sha256(before));layouts.append(guard.tensor_layout_sha256(before))
            for s in ses.values():assert s.append(a)['full_sha256']==frame[-1]
            nexts.append(step(a,p,i))
        formats={}
        for k,s in ses.items():
            b,sc,digest=s.seal();assert sc==scope;name=f'{idx}-{k}.bin';publish_atomic(work/name,b,digest)
            formats[k]=dict(bytes=len(b),sha256=digest,file=name)
        records.append(dict(index=idx,seed=seed,scope=scope,runtime_source_sha256=runtime_pin,raw_sha256=raw,input_sha256=data_sha256(x),events=events,frame_sha256=frame,layout_sha256=layouts,next_receipts=nexts,topology=topo,formats=formats))
        print('producer source',idx,flush=True)
    raw=json.dumps(dict(pid=os.getpid(),native_base='a352312e1feddc8a0db04be4af42655a156bafc4',asset_sha256=asset_sha(asset),records=records,release_permitted=False),indent=2).encode()
    publish_atomic(work/'manifest.json',raw,sha(raw));print('manifest SHA',sha(raw),flush=True)


def binding(r,row,fmt,i):
    return guard.bind_owner_restore(r,expected_head_sha256=head(r),scope=row['scope'],artifact_sha256=fmt['sha256'],expected_runtime_source_sha256=row['runtime_source_sha256'],frame_index=i,source_layout_sha256=row['layout_sha256'][i])


def refuse(r,blob,i,b,old,reason):
    try:guard.restore_archive_into(r,blob,i,binding=b)
    except ValueError as exc:
        if reason not in str(exc):raise
    else:raise RuntimeError('invalid native restore accepted')
    unchanged(r,old);assert not b.consumed

@torch.no_grad()
def verify(asset,work,expected,out):
    raw=(work/'manifest.json').read_bytes();assert sha(raw)==expected;data=json.loads(raw);assert data['pid']!=os.getpid() and data['asset_sha256']==asset_sha(asset)
    for (idx,x,raw_digest,_),row in zip(source(asset),data['records'],strict=True):
        assert row['index']==idx and row['raw_sha256']==raw_digest and row['input_sha256']==data_sha256(x)
        for mode,fmt in row['formats'].items():
            blob=take_file(work/fmt['file']);assert sha(blob)==fmt['sha256'];order=list(range(len(x)));random.Random(581).shuffle(order);times=[]
            for i in order:
                r=make(row['seed']);b=binding(r,row,fmt,i);rng=torch.random.get_rng_state().clone()
                t=time.perf_counter_ns();assert guard.restore_archive_into(r,blob,i,binding=b) is r;times.append(time.perf_counter_ns()-t)
                assert b.consumed and head(r)==row['frame_sha256'][i] and guard.tensor_layout_sha256(export_runtime_tree(r))==row['layout_sha256'][i] and torch.equal(torch.random.get_rng_state(),rng)
                assert step(r,x[i],i)==row['next_receipts'][i]
            # Six independently exercised refusals per file, using an actual
            # post-topology frame. Separate recovery tests cover both fault times.
            i=16;r=make(row['seed']);b=binding(r,row,fmt,i);old=state(r)
            refuse(r,blob,i+1,b,old,'binding')
            refuse(r,blob[:-1]+bytes([blob[-1]^1]),i,b,old,'receipt')
            other=make(row['seed']);refuse(other,blob,i,b,state(other),'binding')
            step(r,x[0],0);refuse(r,blob,i,b,state(r),'stale')
            bad=GenesisSynapse(DIM,WIDTH,USSynapseCfg(density=.6),seed=row['seed']);bad.externally_clocked=True;bad.learning_enabled=False
            refuse(bad,blob,i,binding(bad,row,fmt,i),state(bad),'configuration')
            r=make(row['seed']);b=binding(r,row,fmt,i);guard.restore_archive_into(r,blob,i,binding=b);old=state(r)
            try:guard.restore_archive_into(r,blob,i,binding=b)
            except ValueError:unchanged(r,old)
            else:raise RuntimeError('consumed binding accepted')
            for where in ('stage','post_swap'):
                r=make(row['seed']);b=binding(r,row,fmt,i);old=state(r);rng=torch.random.get_rng_state().clone()
                if where=='stage':
                    native=guard.load_runtime_tree
                    def fail(o,*args,**kw):
                        assert o is None;s=native(o,*args,**kw);s.u_syn.zero_();raise RuntimeError('injected stage')
                    ctx=patch.object(guard,'load_runtime_tree',fail)
                else:
                    native=guard._snapshot
                    def fail(o,*args,**kw):
                        if o is r and vars(o) is not old[2]:raise RuntimeError('injected post-swap')
                        return native(o,*args,**kw)
                    ctx=patch.object(guard,'_snapshot',fail)
                with ctx:
                    try:guard.restore_archive_into(r,blob,i,binding=b)
                    except RuntimeError as err:assert 'injected' in str(err)
                    else:raise RuntimeError('injected error did not fire')
                unchanged(r,old);assert not b.consumed and torch.equal(torch.random.get_rng_state(),rng)
                guard.restore_archive_into(r,blob,i,binding=b);assert b.consumed and step(r,x[i],i)==row['next_receipts'][i]
            fmt.update(exact_bound_restores=len(order),exact_layouts=len(order),exact_next_steps=len(order),rng_unchanged=len(order),invalid_refusals=6,rollback_and_retry=2,restore_median_ns=int(statistics.median(times)),restore_max_ns=max(times))
        print('independent verified',idx,flush=True)
    data['verifier_pid']=os.getpid();data['trusted_manifest_sha256']=expected;out.write_text(json.dumps(data,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--verify',action='store_true');p.add_argument('--expected');p.add_argument('--out',type=Path);a=p.parse_args();torch.set_num_threads(1)
    if a.verify:verify(a.asset,a.work,a.expected,a.out)
    else:a.work.mkdir(parents=True,exist_ok=False);produce(a.asset,a.work)
if __name__=='__main__':main()
