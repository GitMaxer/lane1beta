#!/usr/bin/env python3
"""Actual native owner history persisted, independently restarted, future parity.

Process-cold reader initialization includes file read and trusted digest, not
uncached disk or OS page-cache control. Full and split formats share envelope.
"""
import argparse,hashlib,json,sys,zipfile,time,os,random,statistics
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_sparse_eligibility_receipt as vis,deep_research_v_shd_sparse_eligibility_receipt as aud
from tools.probes.deep_research_v_compact_morph_checkpoint import morph
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.research.resource_owner_checkpoint import capture
from ziwago.research.durable_owner_history import pack,DurableOwnerHistoryReader,publish_atomic
from ziwago.organism.trainer_handoff import data_sha256
def sha(x):return hashlib.sha256(x).hexdigest()
def save(path,data):
    with open(path,"wb") as f:f.write(data);f.flush();os.fsync(f.fileno())
def streams(args):
    p=json.loads(args.matched_inventory.read_text());m=(aud if args.acoustic else vis).manifest(args.assets)
    if m!=p["asset_hashes"]:raise RuntimeError("actual asset identity drift")
    out=[];selected=p["inventory"][args.offset:args.offset+args.records]
    if len(selected)!=args.records:raise RuntimeError("reserve inventory too short")
    from contextlib import ExitStack
    with ExitStack() as stack:
        if args.acoustic:
            import h5py
            files={sp:stack.enter_context(h5py.File(args.assets/f"shd_{sp}.h5","r")) for sp in set(r.get("split","train") for r in selected)}
        else:files={sp:stack.enter_context(zipfile.ZipFile(args.assets/f"{sp}.zip")) for sp in set(r.get("split",str(r["index"]).split("/")[0]) for r in selected)}
        for record in selected:
            idx=record["index"]
            if args.acoustic:
                sp=record.get("split","train");f=files[sp];times=f["spikes/times"][idx];units=f["spikes/units"][idx]
                x,total,cropped=aud.event_bins(times,units)
                if cropped:raise RuntimeError("cropped source")
                if "recording_sha256" in record and data_sha256((torch.as_tensor(times),torch.as_tensor(units)))!=record["recording_sha256"]:raise RuntimeError("actual acoustic raw identity")
            else:
                f=files[record.get("split",str(idx).split("/")[0])];raw=f.read(idx);x,rc=vis.event_bins(raw)
                if sha(raw)!=record["sha256"] or rc["cropped"]:raise RuntimeError("actual source drift")
            if data_sha256(x)!=record["input_sha256"]:raise RuntimeError("actual input drift")
            out.append((idx,x))
    return out
def make(x,width,seed):
    a=GenesisSynapse(x.shape[1],width,USSynapseCfg(density=.35),seed=seed);a.externally_clocked=True;a.learning_enabled=False;return a
def drive_step(a,x,i):
    a.glutamine_rate=(1.,2.,16.,.01)[i%4];p=x[i].clamp(0,.7)
    d=data_sha256(a.drive(p[None]));a.advance_time((1.,.1,5.,1e-7)[i%4],s_pre=p,decay_weights=False,plasticity_enabled=False)
    return dict(drive_sha256=d,next_sha256=data_sha256(export_runtime_tree(a)),source_index=i)
@torch.no_grad()
def produce(args,source):
    out=[]
    for width,seed in ((64,4791),(128,4793)):
        for ordinal,(idx,x) in enumerate(source):
            a=make(x,width,seed);scope=data_sha256((seed,idx,data_sha256(export_runtime_tree(a)))) if args.legacy_scope else data_sha256((seed,idx,data_sha256(x),sha(args.matched_inventory.read_bytes()),data_sha256(export_runtime_tree(a))));frames=[];continuations=[];mid=len(x)//2
            def snapshot():
                frames.append(capture(a,scope));return len(frames)-1
            for i in range(len(x)):
                if i==mid:
                    a.learning_enabled=True;a.advance_time(25.,s_pre=torch.zeros(x.shape[1]),decay_weights=False,plasticity_enabled=True,spend_resource=False);a.learning_enabled=False
                    pruning=morph(a,seed+7)
                    if pruning[0]+pruning[1]==0:raise RuntimeError("actual morph made no topology change")
                take=i%8==0 or i in (mid-1,mid,len(x)-1)
                f=snapshot() if take else None
                step=drive_step(a,x,i)
                if take:continuations.append(dict(frame=f,**step,phase="after_morph" if i>=mid else "before_morph"))
            snapshot();row=dict(width=width,seed=seed,ordinal=ordinal,index=idx,scope=scope,input_sha256=data_sha256(x),full_frame_sha256=[z.full_sha256 for z in frames],continuations=continuations,actual_native_ticks=len(x),morph_prune=pruning[0],morph_sprout=pruning[1],formats={})
            for mode in ("full","split"):
                start=time.perf_counter_ns();b=pack(frames,scope,split=mode=="split",max_delta_depth=args.delta_depth);enc=time.perf_counter_ns()-start
                path=args.work/f"{width}-{ordinal}-{mode}.bin";start=time.perf_counter_ns()
                if args.atomic:publish_atomic(path,b,sha(b))
                else:save(path,b)
                wr=time.perf_counter_ns()-start
                row["formats"][mode]=dict(file=path.name,bytes=len(b),sha256=sha(b),encode_ns=enc,fsync_write_ns=wr)
            out.append(row)
    manifest=dict(records=out,producer_pid=os.getpid(),inventory_sha256=sha(args.matched_inventory.read_bytes()),delta_depth=args.delta_depth,atomic_publication=args.atomic,release_permitted=False)
    m=json.dumps(manifest,indent=2,allow_nan=False).encode()
    if args.atomic:publish_atomic(args.work/"trusted_manifest.json",m,sha(m))
    else:save(args.work/"trusted_manifest.json",m)
    print("producer",os.getpid(),len(out),flush=True)
@torch.no_grad()
def verify(args,source):
    mbyte=(args.work/"trusted_manifest.json").read_bytes()
    if sha(mbyte)!=args.expected_manifest_sha256:raise RuntimeError("trusted producer manifest mismatch")
    m=json.loads(mbyte)
    if m["producer_pid"]==os.getpid() or m["inventory_sha256"]!=sha(args.matched_inventory.read_bytes()):raise RuntimeError("independent process or source identity mismatch")
    for row in m["records"]:
        idx,x=source[row["ordinal"]]
        if idx!=row["index"] or data_sha256(x)!=row["input_sha256"]:raise RuntimeError("source receipt")
        order=list(range(len(row["full_frame_sha256"])));random.Random(42).shuffle(order)
        first=next(z["frame"] for z in row["continuations"] if z["phase"]=="after_morph")
        for mode in (("full","split") if row["ordinal"]%2==0 else ("split","full")):
            fmt=row["formats"][mode];p=args.work/fmt["file"];scope=row["scope"]
            start=time.perf_counter_ns();reader=DurableOwnerHistoryReader.from_file(p,scope,fmt["sha256"]);tree=reader.frame(first);dt=time.perf_counter_ns()-start
            try:DurableOwnerHistoryReader.from_file(p,"0"*64,fmt["sha256"])
            except ValueError:pass
            else:raise RuntimeError("foreign scope accepted")
            if data_sha256(tree)!=row["full_frame_sha256"][first]:raise RuntimeError("first persisted restore")
            seeks=[]
            for j in order:
                start=time.perf_counter_ns();tree=reader.frame(j);seeks.append(time.perf_counter_ns()-start)
                if data_sha256(tree)!=row["full_frame_sha256"][j]:raise RuntimeError("actual persisted random seek")
            for z in row["continuations"]:
                r=make(x,row["width"],row["seed"]);load_runtime_tree(r,reader.frame(z["frame"]),_reuse_current_tensors=True,_remove_missing_attributes=True)
                if drive_step(r,x,z["source_index"])!= {k:z[k] for k in ("drive_sha256","next_sha256","source_index")}:raise RuntimeError("persisted native continuation drift")
            fmt.update(first_read_and_frame_ns=dt,seek_median_ns=int(statistics.median(seeks)),seek_sum_ns=sum(seeks),random_seeks=len(seeks),exact_continuations=len(row["continuations"]),wrong_scope_refused=True)
    m["reader_pid"]=os.getpid();m["trusted_manifest_sha256"]=args.expected_manifest_sha256
    args.output_dir.mkdir(parents=True,exist_ok=True);(args.output_dir/"summary.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("verified independent",os.getpid(),len(m["records"]),flush=True)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--work",type=Path,required=True);q.add_argument("--records",type=int,default=16);q.add_argument("--offset",type=int,default=0);q.add_argument("--acoustic",action="store_true");q.add_argument("--legacy-scope",action="store_true",help="Reproduce predecessor V481/V482 caller scope only; new archives bind input plus inventory");q.add_argument("--atomic",action="store_true");q.add_argument("--delta-depth",type=int,default=0);q.add_argument("--verify",action="store_true");q.add_argument("--expected-manifest-sha256");a=q.parse_args()
    torch.set_num_threads(1);a.work.mkdir(parents=True,exist_ok=True);source=streams(a)
    if a.verify:verify(a,source)
    else:produce(a,source)
if __name__=="__main__":main()
