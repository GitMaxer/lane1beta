#!/usr/bin/env python3
"""V261 actual native compact-only authenticated checkpoints across prune/rebirth."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
from functools import wraps
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import DIM,event_bins
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.compact_only_synapse import CompactOnlySynapse
from ziwago.research.packed_resource_topology import rebind_after_resets,rebase_modal
from ziwago.research.packed_resource_checkpoint import pack_state,restore_state
from ziwago.research.checkpoint_series import CheckpointSeries,CheckpointSeriesReader
from ziwago.research.checkpoint_series_dp import optimize_series
from ziwago.organism.trainer_handoff import data_sha256
def tensors(s):return {k:v for k,v in vars(s).items() if isinstance(v,torch.Tensor)}
@torch.no_grad()
def morph(s,seed):
    s.learning_enabled=True;s.spine_health[s.mask]=.2;torch.manual_seed(seed);native=s._reset_edge_state;coords=[]
    @wraps(native)
    def watch(rows,cols,*args,**kw):
        coords.extend((rows.detach().cpu().long()*s.n_pre+cols.detach().cpu().long()).tolist());return native(rows,cols,*args,**kw)
    s._reset_edge_state=watch
    try:a,b=s.structural_plasticity(prune_thresh=.3,max_frac=.05,error_level=.5,bdnf=.6,allow_pruning=True,allow_sprouting=True)
    finally:delattr(s,"_reset_edge_state");s.learning_enabled=False
    if len(coords)!=a+b:raise RuntimeError("native reset receipt mismatch")
    return a,b,coords
@torch.no_grad()
def run(path,prior,seed):
    rng=np.random.default_rng(seed);inv=[];rows=[]
    with zipfile.ZipFile(path/"Train.zip") as f:
        for record in prior["inventory"]:
            name=record["index"];raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h!=record["sha256"] or rc["cropped"] or data_sha256(x)!=record["input_sha256"]:raise RuntimeError("matched recording drift")
            inv.append(record)
            a=GenesisSynapse(DIM,128,USSynapseCfg(density=.35),seed=seed);b=GenesisSynapse(DIM,128,USSynapseCfg(density=.35),seed=seed)
            for s in (a,b):s.externally_clocked=True;s.learning_enabled=False
            candidate=CompactOnlySynapse(b);state=candidate.state;transitions=[];archives=[];previous_blob=None;previous_mask=None;updates=0;native_ns=packed_ns=0;series=CheckpointSeries(max_depth=3);saved=[];series_append_ns=0
            for i,p in enumerate(x):
                pre=p.clamp(0,.7);dt=(1.,.1,5.,1e-7)[i%4];gln=(1.,2.,16.,.01)[i%4];a.glutamine_rate=b.glutamine_rate=gln
                if not torch.equal(a.drive(pre[None]).view(torch.int32),b.drive(pre[None]).view(torch.int32)):raise RuntimeError("actual drive mismatch")
                t=time.perf_counter_ns();a.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=False);native_ns+=time.perf_counter_ns()-t
                t=time.perf_counter_ns();updates+=candidate.advance(dt,pre);packed_ns+=time.perf_counter_ns()-t
                if hasattr(b,"u_syn") or not torch.equal(a.u_syn.view(torch.int32),candidate.audit_resource().view(torch.int32)):raise RuntimeError("actual compact-only resource mismatch")
                va=tensors(a);del va["u_syn"];vb=tensors(b)
                if va.keys()!=vb.keys() or any(not torch.equal(va[j],vb[j]) for j in va):raise RuntimeError("actual native tensor mismatch")
                if i%8==7 or i in (len(x)//3-2,2*len(x)//3-2,len(x)-1):
                    t=time.perf_counter_ns();blob=pack_state(state,b.mask);mid=time.perf_counter_ns();restored=restore_state(blob,b.mask,hashlib.sha256(blob).hexdigest());end=time.perf_counter_ns()
                    state=restored;candidate.state=state
                    if hasattr(b,"u_syn") or not torch.equal(a.u_syn.view(torch.int32),candidate.audit_resource().view(torch.int32)):raise RuntimeError("actual compact-only checkpoint restore mismatch")
                    archives.append(dict(tick=i,bytes=len(blob),pack_ns=mid-t,restore_ns=end-mid,sha256=hashlib.sha256(blob).hexdigest()));previous_blob=blob;previous_mask=b.mask.clone()
                    t0=time.perf_counter_ns();sr=series.append(blob);series_append_ns+=time.perf_counter_ns()-t0;saved.append((blob,b.mask.clone(),sr))
                if i in (len(x)//3-1,2*len(x)//3-1):
                    old=b.mask.clone();t=time.perf_counter_ns();candidate.close();close_ns=time.perf_counter_ns()-t
                    # Execute genuine native trace-aging on both dense transition
                    # owners, with exact compact resource clock in parallel.
                    age_start=time.perf_counter_ns();p0=torch.zeros(DIM)
                    for s in (a,b):
                        s.learning_enabled=True;s.advance_time(25.,s_pre=p0,decay_weights=False,plasticity_enabled=True,spend_resource=False);s.learning_enabled=False
                    state.step(p0,25.,float(b.glutamine_rate),b.mask)
                    if not torch.equal(state.materialize(b.mask).view(torch.int32),b.u_syn.view(torch.int32)):raise RuntimeError("actual native aging resource mismatch")
                    age_ns=time.perf_counter_ns()-age_start
                    na,sa,ra=morph(a,seed+i);nb,sb,rb=morph(b,seed+i)
                    if (na,sa,ra)!=(nb,sb,rb) or not torch.equal(a.mask,b.mask):raise RuntimeError("matched actual native morphology mismatch")
                    t=time.perf_counter_ns();receipt=rebind_after_resets(state,old,b.mask,torch.tensor(rb,dtype=torch.int64));before=state.storage();rebase=rebase_modal(state,b.mask);candidate=CompactOnlySynapse(b,reuse_state=state);transition_ns=time.perf_counter_ns()-t
                    if candidate.state is not state or not torch.equal(a.u_syn.view(torch.int32),candidate.audit_resource().view(torch.int32)):raise RuntimeError("actual native rebind state mismatch")
                    stale=False
                    if previous_blob is not None and not torch.equal(previous_mask,b.mask):
                        try:restore_state(previous_blob,b.mask,hashlib.sha256(previous_blob).hexdigest())
                        except ValueError:stale=True
                        else:raise RuntimeError("stale compact checkpoint accepted")
                    transitions.append(dict(tick=i,stale_checkpoint_refused=stale,prune=nb,sprout=sb,close_ns=close_ns,age_ns=age_ns,aging_ms=25,rebind_open_ns=transition_ns,before_rebase_bytes=before,after_rebase_bytes=state.storage(),**receipt,**rebase))
            candidate.close()
            t0=time.perf_counter_ns();series_blob=series.pack();reader=CheckpointSeriesReader(series_blob,hashlib.sha256(series_blob).hexdigest());decode_ns=0
            for j in reversed(range(len(saved))):
                original,mask,sr=saved[j];t1=time.perf_counter_ns();restored_bytes=reader.frame(j);decode_ns+=time.perf_counter_ns()-t1
                if restored_bytes!=original:raise RuntimeError("actual native checkpoint series parity")
                restore_state(restored_bytes,mask,hashlib.sha256(restored_bytes).hexdigest())
            depth_results=[]
            for depth,advanced,variable in ((3,False,False),(7,False,False),(3,False,True),(7,False,True),(3,True,True),(7,True,True)):
                candidate_series=CheckpointSeries(max_depth=depth,advanced_transforms=advanced,variable_delta=variable);t2=time.perf_counter_ns()
                rec=[candidate_series.append(z[0]) for z in saved];encoded=candidate_series.pack();encode_ns=time.perf_counter_ns()-t2
                t2=time.perf_counter_ns();rd=CheckpointSeriesReader(encoded,hashlib.sha256(encoded).hexdigest());decode=0
                for j in reversed(range(len(saved))):
                    t3=time.perf_counter_ns();b2=rd.frame(j);decode+=time.perf_counter_ns()-t3
                    if b2!=saved[j][0]:raise RuntimeError("actual depth series mismatch")
                t4=time.perf_counter_ns();opt,oi=optimize_series([z[0] for z in saved],max_depth=depth,advanced_transforms=advanced,variable_delta=variable);opt_ns=time.perf_counter_ns()-t4
                if len(opt)>len(encoded):raise RuntimeError("offline schedule larger than greedy")
                opt_reader=CheckpointSeriesReader(opt,hashlib.sha256(opt).hexdigest());opt_decode=0
                for j in reversed(range(len(saved))):
                    t5=time.perf_counter_ns();ov=opt_reader.frame(j);opt_decode+=time.perf_counter_ns()-t5
                    if ov!=saved[j][0]:raise RuntimeError("actual optimized source archive mismatch")
                depth_results.append(dict(optimal_bytes=len(opt),optimal_encode_ns=opt_ns,optimal_decode_ns=opt_decode,depth=depth,advanced=advanced,variable=variable,total_bytes=len(encoded),payload_bytes=sum(z["payload_bytes"] for z in rec),delta_frames=sum(not z["mode"].startswith("key") for z in rec),codecs={k:sum(z["mode"]==k for z in rec) for k in ("key","key_shuffle","xor","xor_shuffle","sub","sub_shuffle","xor_resize","xor_resize_shuffle","sub_resize","sub_resize_shuffle")},encode_ns=encode_ns,random_decode_ns=decode))
            series_receipt=dict(depth_results=depth_results,frames=len(saved),raw_bytes=sum(len(z[0]) for z in saved),independent_zlib_bytes=sum(z[2]["independent_zlib_bytes"] for z in saved),series_payload_bytes=sum(z[2]["payload_bytes"] for z in saved),series_total_bytes=len(series_blob),delta_frames=sum(z[2]["mode"]=="xor" for z in saved),append_ns=series_append_ns,random_decode_ns=decode_ns,max_depth=max(z[2]["depth"] for z in saved))
            if not torch.equal(a.u_syn,b.u_syn):raise RuntimeError("actual final native resource mismatch")
            rows.append(dict(seed=seed,index=name,ticks=len(x),native_ns=native_ns,packed_ns=packed_ns,logical_packed_positions=updates,logical_dense_positions=len(x)*a.u_syn.numel(),final_resource_bytes=a.u_syn.numel()*4,final_packed_bytes=state.storage(),transitions=transitions,archives=archives,series=series_receipt))
            if len(inv)==16:break
    return dict(seed=seed,inventory=inv,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);prior=json.loads(a.matched_inventory.read_text());runs=[];rows=[]
    if prior["asset_hashes"]!=m:raise ValueError("matched manifest drift")
    for p in prior["runs"]:
        seed=p["seed"];r=run(a.assets,p,seed);rows.extend(r.pop("rows"));runs.append(r);print(seed,flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,matched_source=str(a.matched_inventory),repeat_source_intentional=True,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    v=[t for r in rows for t in r["transitions"]];arc=[a for r in rows for a in r["archives"]];s=dict(depth_comparison={f"{depth}:{advanced}:{variable}":{k:sum(z[k] for r in rows for z in r["series"]["depth_results"] if z["depth"]==depth and z["advanced"]==advanced and z["variable"]==variable) for k in ("total_bytes","payload_bytes","delta_frames","encode_ns","random_decode_ns","optimal_bytes","optimal_encode_ns","optimal_decode_ns")} for depth,advanced,variable in ((3,False,False),(7,False,False),(3,False,True),(7,False,True),(3,True,True),(7,True,True))},series={k:sum(r["series"][k] for r in rows) for k in ("frames","raw_bytes","independent_zlib_bytes","series_payload_bytes","series_total_bytes","delta_frames","append_ns","random_decode_ns")},actual_archive_restores=len(arc),archive_bytes=sum(a["bytes"] for a in arc),archive_pack_ns=sum(a["pack_ns"] for a in arc),archive_restore_ns=sum(a["restore_ns"] for a in arc),stale_archive_refusals=sum(t["stale_checkpoint_refused"] for t in v),actual_native_clock_calls=2*sum(r["ticks"] for r in rows)+2*len(v),actual_native_aging_elapsed_ms=50*len(v),actual_native_drives=2*sum(r["ticks"] for r in rows),initial_dense_seeds=len(rows),actual_reopens=len(v),totals={k:sum(r[k] for r in rows) for k in ("native_ns","packed_ns","logical_packed_positions","logical_dense_positions","final_resource_bytes","final_packed_bytes")},topology={k:sum(r[k] for r in v) for k in ("prune","sprout","same_final_reset_edges","close_ns","age_ns","rebind_open_ns","before_rebase_bytes","after_rebase_bytes")},release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
