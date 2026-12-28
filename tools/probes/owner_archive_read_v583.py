#!/usr/bin/env python3
"""Protected restore with one-shot vs bounded prepared immutable archive index."""
from __future__ import annotations
import argparse,json,os,random,statistics,sys,time,tracemalloc
from pathlib import Path
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.owner_archive_p1_incremental import source,make,step,asset_sha,DIM,WIDTH
from tools.probes.owner_archive_restore_v581 import binding,head,state,unchanged
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive import owner_restore_contract as guard
from tools.probes.deep_research.owner_archive.durable_owner_history import sha,take_file
from tools.probes.deep_research.owner_archive.prepared_owner_archive import PreparedOwnerArchive


def prepared_index(blob,row,fmt):return PreparedOwnerArchive(blob,row['scope'],fmt['sha256'])


def verify_frame(r,b,row,i,x,rng):
    assert b.consumed and head(r)==row['frame_sha256'][i] and guard.tensor_layout_sha256(export_runtime_tree(r))==row['layout_sha256'][i] and torch.equal(torch.random.get_rng_state(),rng)
    assert step(r,x[i],i)==row['next_receipts'][i]


def invalid_controls(p,blob,row,fmt,x):
    i=16;r=make(row['seed']);b=binding(r,row,fmt,i);old=state(r)
    def fail(receiver,index,intent,prior,match):
        try:guard.restore_prepared_archive_into(receiver,p,index,binding=intent)
        except ValueError as exc:assert match in str(exc)
        else:raise RuntimeError('invalid prepared restore accepted')
        unchanged(receiver,prior);assert not intent.consumed
    fail(r,i+1,b,old,'binding')
    foreign=make(row['seed']);fail(foreign,i,b,state(foreign),'binding')
    wrong=guard.bind_owner_restore(r,expected_head_sha256=head(r),scope=row['scope'],artifact_sha256='0'*64,expected_runtime_source_sha256=row['runtime_source_sha256'],frame_index=i)
    fail(r,i,wrong,old,'binding')
    limited=guard.bind_owner_restore(r,expected_head_sha256=head(r),scope=row['scope'],artifact_sha256=fmt['sha256'],expected_runtime_source_sha256=row['runtime_source_sha256'],frame_index=i,max_owner_bytes=1024*1024)
    fail(r,i,limited,old,'budget')
    step(r,x[0],0);fail(r,i,b,state(r),'stale')
    bad=GenesisSynapse(DIM,WIDTH,USSynapseCfg(density=.6),seed=row['seed']);bad.externally_clocked=True;bad.learning_enabled=False
    fail(bad,i,binding(bad,row,fmt,i),state(bad),'configuration')
    r=make(row['seed']);b=binding(r,row,fmt,i);guard.restore_prepared_archive_into(r,p,i,binding=b);old=state(r)
    try:guard.restore_prepared_archive_into(r,p,i,binding=b)
    except ValueError:unchanged(r,old)
    else:raise RuntimeError('consumed binding accepted')
    try:prepared_index(blob[:-1]+bytes([blob[-1]^1]),row,fmt)
    except ValueError:pass
    else:raise RuntimeError('wrong digest prepared')
    for where in ('stage','post_swap'):
        r=make(row['seed']);b=binding(r,row,fmt,i);old=state(r);rng=torch.random.get_rng_state().clone()
        if where=='stage':
            native=guard.load_runtime_tree
            def fail_stage(o,*args,**kw):
                assert o is None;s=native(o,*args,**kw);s.u_syn.zero_();raise RuntimeError('injected stage')
            ctx=patch.object(guard,'load_runtime_tree',fail_stage)
        else:
            native=guard._snapshot
            def fail_swap(o,*args,**kw):
                if o is r and vars(o) is not old[2]:raise RuntimeError('injected post-swap')
                return native(o,*args,**kw)
            ctx=patch.object(guard,'_snapshot',fail_swap)
        with ctx:
            try:guard.restore_prepared_archive_into(r,p,i,binding=b)
            except RuntimeError as err:assert 'injected' in str(err)
            else:raise RuntimeError('injected error did not fire')
        unchanged(r,old);assert not b.consumed and torch.equal(torch.random.get_rng_state(),rng)
        guard.restore_prepared_archive_into(r,p,i,binding=b);verify_frame(r,b,row,i,x,rng)
    return dict(invalid_restore_refusals=7,corrupt_open_refusals=1,rollback_and_retry=2)

@torch.no_grad()
def run(asset,work,expected,out):
    raw=(work/'manifest.json').read_bytes();assert sha(raw)==expected;data=json.loads(raw);assert data['pid']!=os.getpid() and data['asset_sha256']==asset_sha(asset)
    rows=[];rng=random.Random(583)
    for ordinal,((idx,x,raw_digest,_),row) in enumerate(zip(source(asset),data['records'],strict=True)):
        assert row['index']==idx and row['raw_sha256']==raw_digest and row['input_sha256']==data_sha256(x)
        distinct=rng.sample(range(len(x)),24);nearby=[48,49,50,48,51,50,52,49]*3
        for mode,fmt in row['formats'].items():
            blob=take_file(work/fmt['file']);assert sha(blob)==fmt['sha256']
            # Python traced allocation overhead measured outside timed path. The
            # input bytes already exist, so this is not total RSS or PyTorch RAM.
            tracemalloc.start();p=prepared_index(blob,row,fmt);current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            index=dict(raw_index_bytes=p.raw_index_bytes,index_nodes=p.index_nodes,retained_component_bytes=len(p.tensor.blob)+(len(p.resource.blob) if p.resource else 0),traced_current_bytes=current,traced_peak_bytes=peak)
            negative=invalid_controls(p,blob,row,fmt,x);del p
            for workload,order in [('distinct',distinct),('nearby_repeat',nearby)]:
                times=[];prepare_ns=[]
                for rep in range(2):
                    # Construction charged once per 24 fresh guarded operations;
                    # cold estimate uses actual first-operation pair + this cost.
                    t=time.perf_counter_ns();p=prepared_index(blob,row,fmt);prepare_ns.append(time.perf_counter_ns()-t)
                    for j,i in enumerate(order):
                        pair=dict(frame=i,repeat=rep)
                        for k in (('one_shot','prepared') if (rep+j+ordinal)%2==0 else ('prepared','one_shot')):
                            r=make(row['seed']);rng_state=torch.random.get_rng_state().clone();t=time.perf_counter_ns();b=binding(r,row,fmt,i);bt=time.perf_counter_ns()-t
                            t=time.perf_counter_ns()
                            if k=='one_shot':assert guard.restore_archive_into(r,blob,i,binding=b) is r
                            else:assert guard.restore_prepared_archive_into(r,p,i,binding=b) is r
                            rt=time.perf_counter_ns()-t;verify_frame(r,b,row,i,x,rng_state);pair[k]=dict(bind_ns=bt,restore_ns=rt,total_ns=bt+rt)
                        times.append(pair)
                    del p
                rows.append(dict(index=idx,mode=mode,workload=workload,archive_sha256=fmt['sha256'],archive_bytes=fmt['bytes'],distinct_indices=len(set(order)),preparation_ns=prepare_ns,pairs=times,index_stats=index,negative=negative if workload=='distinct' else None))
        print('matched actual source',idx,flush=True)
    result=dict(receiver_main='a352312e1feddc8a0db04be4af42655a156bafc4',reference_branch='5c92c788f199908250905c6fe131e3f6294c02aa',producer_manifest_sha256=expected,producer_pid=data['pid'],verifier_pid=os.getpid(),runtime_source_sha256=data['records'][0]['runtime_source_sha256'],rows=rows,release_permitted=False)
    out.write_text(json.dumps(result,indent=2)+'\n')


def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--asset',type=Path,required=True);q.add_argument('--work',type=Path,required=True);q.add_argument('--expected',required=True);q.add_argument('--out',type=Path,required=True);a=q.parse_args();torch.set_num_threads(1);run(a.asset,a.work,a.expected,a.out)
if __name__=='__main__':main()
