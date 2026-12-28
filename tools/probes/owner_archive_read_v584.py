#!/usr/bin/env python3
"""Bounded intra-frame memo: matched decode-only and protected restore on real SHD archives."""
from __future__ import annotations
import argparse,json,os,random,sys,time
from pathlib import Path
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.owner_archive_p1_incremental import source,make,step,asset_sha
from tools.probes.owner_archive_restore_v581 import binding,head
from tools.probes.owner_archive_read_v583 import verify_frame,invalid_controls
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive import owner_restore_contract as guard
from tools.probes.deep_research.owner_archive.durable_owner_history import sha,take_file
from tools.probes.deep_research.owner_archive.prepared_owner_archive import PreparedOwnerArchive

CAP=256*1024

@torch.no_grad()
def run(asset,work,expected,out):
    raw=(work/'manifest.json').read_bytes();assert sha(raw)==expected;data=json.loads(raw);assert data['pid']!=os.getpid() and data['asset_sha256']==asset_sha(asset)
    rows=[];rng=random.Random(584)
    for ordinal,((idx,x,raw_digest,_),row) in enumerate(zip(source(asset),data['records'],strict=True)):
        assert row['index']==idx and row['raw_sha256']==raw_digest and row['input_sha256']==data_sha256(x)
        distinct=rng.sample(range(len(x)),24);nearby=[48,49,50,48,51,50,52,49]*3
        for mode,fmt in row['formats'].items():
            blob=take_file(work/fmt['file']);assert sha(blob)==fmt['sha256'];p=PreparedOwnerArchive(blob,row['scope'],fmt['sha256'])
            order=list(range(len(x)));rng.shuffle(order);decode=[]
            for j,i in enumerate(order):
                # Record logical and physical payload work separately from timings.
                a,ac=p.tensor.frame(i,return_stats=True);b,bc=p.tensor.frame(i,payload_memo_bytes=CAP,return_stats=True)
                assert data_sha256(a)==data_sha256(b) and guard.tensor_layout_sha256(a)==guard.tensor_layout_sha256(b)
                assert ac['logical_work_bytes']==bc['logical_work_bytes'] and bc['physical_payload_work_bytes']<=ac['physical_payload_work_bytes'] and bc['memo_retained_bytes']<=CAP
                rec=dict(frame=i,uncached_stats=ac,memo_stats=bc,uncached_ns=[],memo_ns=[])
                for rep in range(2):
                    for k,cap in ((('uncached',0),('memo',CAP)) if (rep+j+ordinal)%2==0 else (('memo',CAP),('uncached',0))):
                        t=time.perf_counter_ns();tree=p.frame(i,payload_memo_bytes=cap);rec[k+'_ns'].append(time.perf_counter_ns()-t)
                        assert data_sha256(tree)==row['frame_sha256'][i] and guard.tensor_layout_sha256(tree)==row['layout_sha256'][i]
                decode.append(rec)
            # Reuse the actual V583 refusal/rollback probe with the explicit
            # memo-enabled public entry point, including retry and next drive.
            native=guard.restore_prepared_archive_into
            def memo_restore(receiver,prepared,index,*,binding,payload_memo_bytes=CAP):
                return native(receiver,prepared,index,binding=binding,payload_memo_bytes=payload_memo_bytes)
            with patch.object(guard,'restore_prepared_archive_into',memo_restore):negative=invalid_controls(p,blob,row,fmt,x)
            workloads=[]
            for label,seq in [('distinct',distinct),('nearby_repeat',nearby)]:
                pairs=[]
                for rep in range(2):
                    for j,i in enumerate(seq):
                        pair=dict(frame=i,repeat=rep)
                        for k,cap in ((('uncached',0),('memo',CAP)) if (rep+j+ordinal)%2==0 else (('memo',CAP),('uncached',0))):
                            r=make(row['seed']);rng_state=torch.random.get_rng_state().clone();t=time.perf_counter_ns();intent=binding(r,row,fmt,i);bt=time.perf_counter_ns()-t
                            t=time.perf_counter_ns();assert guard.restore_prepared_archive_into(r,p,i,binding=intent,payload_memo_bytes=cap) is r;rt=time.perf_counter_ns()-t
                            verify_frame(r,intent,row,i,x,rng_state);pair[k]=dict(bind_ns=bt,restore_ns=rt,total_ns=bt+rt)
                        pairs.append(pair)
                workloads.append(dict(workload=label,distinct_indices=len(set(seq)),pairs=pairs))
            rows.append(dict(index=idx,mode=mode,archive_sha256=fmt['sha256'],archive_bytes=fmt['bytes'],decode_measurements=decode,workloads=workloads,negative=negative))
        print('matched actual source',idx,flush=True)
    result=dict(receiver_main='a352312e1feddc8a0db04be4af42655a156bafc4',reference_branch='d5788f33d0aba3ab96fbce29d59c5fdd60e91515',producer_manifest_sha256=expected,producer_pid=data['pid'],verifier_pid=os.getpid(),runtime_source_sha256=data['records'][0]['runtime_source_sha256'],memo_cap_bytes=CAP,rows=rows,release_permitted=False)
    out.write_text(json.dumps(result,indent=2)+'\n')


def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--asset',type=Path,required=True);q.add_argument('--work',type=Path,required=True);q.add_argument('--expected',required=True);q.add_argument('--out',type=Path,required=True);a=q.parse_args();torch.set_num_threads(1);run(a.asset,a.work,a.expected,a.out)
if __name__=='__main__':main()
