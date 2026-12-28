#!/usr/bin/env python3
"""Actual repeated native owner history capture, streaming vs batch envelope."""
import argparse,json,sys,time,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_durable_owner_history import streams,make,drive_step,sha,verify
from tools.probes.deep_research_v_compact_morph_checkpoint import morph
from ziwago.research.resource_owner_checkpoint import capture
from ziwago.research.streaming_owner_history import StreamingOwnerHistory
from ziwago.research.durable_owner_history import pack,publish_atomic
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
def logical_tensor_bytes(v,seen):
    if isinstance(v,torch.Tensor):
        if id(v) in seen:return 0
        seen.add(id(v));return v.numel()*v.element_size()
    if type(v) is dict:return sum(logical_tensor_bytes(x,seen) for x in v.values())
    if type(v) in (tuple,list):return sum(logical_tensor_bytes(x,seen) for x in v)
    return 0
@torch.no_grad()
def produce(a,source):
    out=[]
    for width,seed in ((64,5321),(128,5323)):
        for ordinal,(idx,x) in enumerate(source):
            a0=make(x,width,seed);scope=data_sha256((seed,idx,data_sha256(x),sha(a.matched_inventory.read_bytes()),data_sha256(export_runtime_tree(a0))))
            builders={m:StreamingOwnerHistory(scope,split=m=="split",max_delta_depth=3,exact_receipt_each_append=not a.bound_only) for m in ("full","split")}
            frames=[];continuations=[];enc={k:0 for k in builders};capture_ns=0;mid=len(x)//2
            def snapshot():
                nonlocal capture_ns
                t=time.perf_counter_ns();z=capture(a0,scope);capture_ns+=time.perf_counter_ns()-t
                frames.append(z.full_sha256)
                for k,stream in builders.items():
                    t=time.perf_counter_ns();stream.append(z);enc[k]+=time.perf_counter_ns()-t
                return len(frames)-1
            for i in range(len(x)):
                if i==mid:
                    a0.learning_enabled=True;a0.advance_time(25.,s_pre=torch.zeros(x.shape[1]),decay_weights=False,plasticity_enabled=True,spend_resource=False);a0.learning_enabled=False
                    pruning=morph(a0,seed+7)
                    if pruning[0]+pruning[1]==0:raise RuntimeError("actual morphology made no edge changes")
                take=i%8==0 or i in (mid-1,mid,len(x)-1)
                f=snapshot() if take else None;step=drive_step(a0,x,i)
                if take:continuations.append(dict(frame=f,**step,phase="after_morph" if i>=mid else "before_morph"))
            snapshot()
            # Independent same-input native owner batch arm, not retaining any
            # old tensors in the streaming builder. Re-acquire each checkpoint.
            b=make(x,width,seed);batch=[];batch_cap=0;batch_ticks=0
            for i in range(len(x)):
                if i==mid:
                    b.learning_enabled=True;b.advance_time(25.,s_pre=torch.zeros(x.shape[1]),decay_weights=False,plasticity_enabled=True,spend_resource=False);b.learning_enabled=False
                    q=morph(b,seed+7)
                    if q!=pruning:raise RuntimeError("actual paired morphology")
                take=i%8==0 or i in (mid-1,mid,len(x)-1)
                if take:
                    tt=time.perf_counter_ns();z=capture(b,scope);batch_cap+=time.perf_counter_ns()-tt
                    if z.full_sha256!=frames[len(batch)]:raise RuntimeError("actual paired native checkpoint differs")
                    batch.append(z)
                step=drive_step(b,x,i);batch_ticks+=1
                if take:
                    c=continuations[len(batch)-1]
                    if any(step[k]!=c[k] for k in step):raise RuntimeError("actual paired native continuation differs")
            batch.append(capture(b,scope))
            if batch[-1].full_sha256!=frames[-1]:raise RuntimeError("paired terminal source")
            seen=set();batch_native=sum(logical_tensor_bytes(z.partial,seen) for z in batch);batch_resource=sum(len(z.resource) for z in batch)
            row=dict(width=width,seed=seed,ordinal=ordinal,index=idx,scope=scope,input_sha256=data_sha256(x),full_frame_sha256=frames,continuations=continuations,actual_native_ticks=len(x),actual_batch_native_ticks=batch_ticks,actual_stream_capture_ns=capture_ns,actual_batch_capture_ns=batch_cap,batch_retained_partial_tensor_bytes=batch_native,batch_retained_resource_archive_bytes=batch_resource,morph_prune=pruning[0],morph_sprout=pruning[1],formats={})
            for mode in ("full","split"):
                t=time.perf_counter_ns();blob=builders[mode].pack();seal=time.perf_counter_ns()-t
                t=time.perf_counter_ns();baseline=pack(batch,scope,split=mode=="split",max_delta_depth=3);bs=time.perf_counter_ns()-t
                if blob!=baseline:raise RuntimeError("streaming and batch durable bytes differ")
                p=a.work/f"{width}-{ordinal}-{mode}.bin";t=time.perf_counter_ns();publish_atomic(p,blob,sha(blob));wr=time.perf_counter_ns()-t
                row["formats"][mode]=dict(file=p.name,bytes=len(blob),sha256=sha(blob),encode_ns=enc[mode]+seal,fsync_write_ns=wr,batch_pack_ns=bs,stream_append_ns=enc[mode],stream_seal_ns=seal,stream_retained_logical=builders[mode].report(),exact_batch_bytes=True)
            out.append(row)
    manifest=dict(records=out,producer_pid=os.getpid(),inventory_sha256=sha(a.matched_inventory.read_bytes()),delta_depth=3,atomic_publication=True,streaming=True,bound_only=a.bound_only,release_permitted=False)
    m=json.dumps(manifest,indent=2,allow_nan=False).encode();publish_atomic(a.work/"trusted_manifest.json",m,sha(m));print("streaming actual producer",os.getpid(),len(out),flush=True)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--work",type=Path,required=True);q.add_argument("--records",type=int,default=20);q.add_argument("--offset",type=int,default=0);q.add_argument("--acoustic",action="store_true");q.add_argument("--bound-only",action="store_true");q.add_argument("--verify",action="store_true");q.add_argument("--expected-manifest-sha256");a=q.parse_args();torch.set_num_threads(1);a.work.mkdir(parents=True,exist_ok=True);source=streams(a)
    if a.verify:verify(a,source)
    else:produce(a,source)
if __name__=="__main__":main()
