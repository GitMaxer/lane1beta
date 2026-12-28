#!/usr/bin/env python3
"""Actual explicit exclusive owner archive session and separate native restart."""
import argparse,json,sys,time,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_durable_owner_history import streams,make,drive_step,sha,verify
from tools.probes.deep_research_v_compact_morph_checkpoint import morph
from ziwago.research.streaming_owner_history import LiveOwnerArchiveSession
from ziwago.research.resource_owner_checkpoint import capture
from ziwago.research.durable_owner_history import publish_atomic,pack
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def produce(a,source):
    out=[]
    for width,seed in ((64,5421),(128,5423)):
        for ordinal,(idx,x) in enumerate(source):
            owner=make(x,width,seed);foreign=make(x,width,seed);run_id=data_sha256((seed,idx,data_sha256(x),sha(a.matched_inventory.read_bytes())))
            sessions={m:LiveOwnerArchiveSession(owner,run_id,split=m=="split",max_delta_depth=3,exact_receipt_each_append=False) for m in ("full","split")}
            scope=sessions["full"].scope
            if scope!=sessions["split"].scope:raise RuntimeError("actual owner scope")
            frames=[];continuations=[];enc={k:0 for k in sessions};mid=len(x)//2;stored=[]
            def snap():
                z=capture(owner,scope);stored.append(z);frames.append(z.full_sha256)
                for k,s in sessions.items():
                    t=time.perf_counter_ns();r=s.append(owner);enc[k]+=time.perf_counter_ns()-t
                    if r["full_sha256"]!=z.full_sha256:raise RuntimeError("actual source receipt")
                    # An independent same-seed owner object must be refused
                    # without mutation, even when coordinates match.
                    prior=s.seal()[2]
                    try:s.append(foreign)
                    except ValueError:pass
                    else:raise RuntimeError("actual foreign owner accepted")
                    if s.seal()[2]!=prior:raise RuntimeError("actual foreign refusal mutated history")
                return len(frames)-1
            for i in range(len(x)):
                if i==mid:
                    owner.learning_enabled=True;owner.advance_time(25.,s_pre=torch.zeros(x.shape[1]),decay_weights=False,plasticity_enabled=True,spend_resource=False);owner.learning_enabled=False;pruning=morph(owner,seed+7)
                take=i%8==0 or i in (mid-1,mid,len(x)-1)
                f=snap() if take else None;step=drive_step(owner,x,i)
                if take:continuations.append(dict(frame=f,**step,phase="after_morph" if i>=mid else "before_morph"))
            snap()
            row=dict(width=width,seed=seed,ordinal=ordinal,index=idx,scope=scope,input_sha256=data_sha256(x),full_frame_sha256=frames,continuations=continuations,actual_native_ticks=len(x),morph_prune=pruning[0],morph_sprout=pruning[1],formats={})
            for mode,s in sessions.items():
                t=time.perf_counter_ns();blob,ss,digest=s.seal();seal=time.perf_counter_ns()-t
                if blob!=pack(stored,scope,split=mode=="split",max_delta_depth=3):raise RuntimeError("actual session vs batch bytes")
                p=a.work/f"{width}-{ordinal}-{mode}.bin";t=time.perf_counter_ns();receipt=s.publish(p);wr=time.perf_counter_ns()-t
                if receipt["scope"]!=ss or receipt["archive_sha256"]!=digest:raise RuntimeError("actual publication scope")
                row["formats"][mode]=dict(file=p.name,bytes=len(blob),sha256=digest,encode_ns=enc[mode]+seal,fsync_write_ns=wr,actual_foreign_owner_refusals=len(frames),exact_batch_bytes=True)
            out.append(row)
    m=json.dumps(dict(records=out,producer_pid=os.getpid(),inventory_sha256=sha(a.matched_inventory.read_bytes()),atomic_publication=True,delta_depth=3,release_permitted=False),indent=2,allow_nan=False).encode()
    publish_atomic(a.work/"trusted_manifest.json",m,sha(m));print("actual exclusive session",os.getpid(),len(out),flush=True)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--work",type=Path,required=True);q.add_argument("--records",type=int,default=8);q.add_argument("--offset",type=int,default=0);q.add_argument("--acoustic",action="store_true");q.add_argument("--verify",action="store_true");q.add_argument("--expected-manifest-sha256");a=q.parse_args();torch.set_num_threads(1);a.work.mkdir(parents=True,exist_ok=True);source=streams(a)
    if a.verify:verify(a,source)
    else:produce(a,source)
if __name__=="__main__":main()
