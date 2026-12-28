#!/usr/bin/env python3
"""Actual native equivalent full/split history with bounded compressed metadata."""
import argparse,hashlib,json,sys,zipfile,time,zlib
from pathlib import Path
import torch
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_sparse_eligibility_receipt as vis,deep_research_v_shd_sparse_eligibility_receipt as aud
from tools.probes.deep_research_v_compact_morph_checkpoint import morph
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.research.resource_owner_checkpoint import capture,restore_into,reconstruct
from ziwago.research.resource_owner_timeline import ResourceOwnerTimeline,ResourceOwnerTimelineReader
from ziwago.research.tensor_tree_history import TensorTreeHistory,TensorTreeHistoryReader
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(streams,seed,width):
    results=[]
    for name,x in streams[:16]:
        a=GenesisSynapse(x.shape[1],width,USSynapseCfg(density=.35),seed=seed);b=GenesisSynapse(x.shape[1],width,USSynapseCfg(density=.35),seed=seed)
        for s in (a,b):s.externally_clocked=True;s.learning_enabled=False
        scope=data_sha256((seed,name,data_sha256(export_runtime_tree(a))));cut=len(x)//3;middle=2*len(x)//3;timeline=ResourceOwnerTimeline(scope);stored=[]
        for i,p in enumerate(x[:cut]):
            a.glutamine_rate=(1.,2.,16.,.01)[i%4];a.advance_time((1.,.1,5.,1e-7)[i%4],s_pre=p.clamp(0,.7),decay_weights=False,plasticity_enabled=False)
            if i%8==7 and i!=cut-1:
                t0=capture(a,scope);timeline.append(t0);stored.append(t0)
        full=export_runtime_tree(a);t=time.perf_counter_ns();z=capture(a,scope);cap_ns=time.perf_counter_ns()-t;timeline.append(z);stored.append(z);m,blob,d,partials=timeline.seal();reader=ResourceOwnerTimelineReader(m,blob,partials,scope,d);z=reader.frame(len(stored)-1)
        # Independently mutate receiver first; failed scope restores cannot
        # alter its actual native state. Full dense reference remains a.
        b.advance_time(3.,s_pre=x[cut].clamp(0,.7),decay_weights=False,plasticity_enabled=False);before=data_sha256(export_runtime_tree(b))
        try:restore_into(b,z,"0"*64,z.receipt_sha256)
        except ValueError:pass
        else:raise RuntimeError("wrong source scope admitted")
        if data_sha256(export_runtime_tree(b))!=before:raise RuntimeError("wrong source changed native receiver")
        t=time.perf_counter_ns();restore_into(b,z,scope,z.receipt_sha256);split_restore_ns=time.perf_counter_ns()-t
        control=GenesisSynapse(x.shape[1],width,USSynapseCfg(density=.35),seed=seed);t=time.perf_counter_ns();load_runtime_tree(control,full,_reuse_current_tensors=True,_remove_missing_attributes=True);dense_restore_ns=time.perf_counter_ns()-t
        if data_sha256(export_runtime_tree(control))!=data_sha256(export_runtime_tree(b)):raise RuntimeError("native dense/split restore parity")
        future=0
        for i,p in enumerate(x[cut:middle],cut):
            for s in (a,b):s.glutamine_rate=(1.,2.,16.,.01)[i%4]
            pre=p.clamp(0,.7);dt=(1.,.1,5.,1e-7)[i%4]
            if not torch.equal(a.drive(pre[None]).view(torch.int32),b.drive(pre[None]).view(torch.int32)):raise RuntimeError("actual restored drive drift")
            for s in (a,b):s.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=False)
            if data_sha256(export_runtime_tree(b))!=data_sha256(export_runtime_tree(a)):raise RuntimeError("actual future full native state drift")
            future+=1
            if i%8==7:
                t0=capture(a,scope);timeline.append(t0);stored.append(t0)
        for syn in (a,b):
            syn.learning_enabled=True;syn.advance_time(25.,s_pre=torch.zeros(x.shape[1]),decay_weights=False,plasticity_enabled=True,spend_resource=False);syn.learning_enabled=False
        ma=morph(a,seed+7);mb=morph(b,seed+7)
        if ma!=mb or data_sha256(export_runtime_tree(a))!=data_sha256(export_runtime_tree(b)):raise RuntimeError("actual future native morphology drift")
        if ma[0]+ma[1]<1:raise RuntimeError("actual morphology made no edge changes")
        t=time.perf_counter_ns();z2=capture(a,scope);postcap_ns=time.perf_counter_ns()-t;timeline.append(z2);stored.append(z2);m,blob,d,partials=timeline.seal();reader=ResourceOwnerTimelineReader(m,blob,partials,scope,d);z2=reader.frame(len(stored)-1)
        # Mix old resource bytes with current owner metadata: must refuse
        # before mutating current receiver, independently of target values.
        before=data_sha256(export_runtime_tree(b))
        try:restore_into(b,replace(z2,resource=z.resource),scope,z2.receipt_sha256)
        except ValueError:pass
        else:raise RuntimeError("cross-topology resource payload accepted")
        if data_sha256(export_runtime_tree(b))!=before:raise RuntimeError("mismatch mutated native receiver")
        b.advance_time(2.,s_pre=x[middle].clamp(0,.7),decay_weights=False,plasticity_enabled=False)
        t=time.perf_counter_ns();restore_into(b,z2,scope,z2.receipt_sha256);postrestore_ns=time.perf_counter_ns()-t
        for i,p in enumerate(x[middle:],middle):
            pre=p.clamp(0,.7);dt=(1.,.1,5.,1e-7)[i%4]
            for syn in (a,b):syn.glutamine_rate=(1.,2.,16.,.01)[i%4]
            if not torch.equal(a.drive(pre[None]).view(torch.int32),b.drive(pre[None]).view(torch.int32)):raise RuntimeError("actual post-morph future drive drift")
            for syn in (a,b):syn.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=False)
            if data_sha256(export_runtime_tree(b))!=data_sha256(export_runtime_tree(a)):raise RuntimeError("actual post-morph full native state drift")
            future+=1
            if i%8==7 or i==len(x)-1:
                t0=capture(a,scope);timeline.append(t0);stored.append(t0)
        m,blob,d,partials=timeline.seal();reader=ResourceOwnerTimelineReader(m,blob,partials,scope,d);decode_ns=0
        for j in reversed(range(len(stored))):
            start=time.perf_counter_ns();cp=reader.frame(j);decode_ns+=time.perf_counter_ns()-start
            if cp.receipt_sha256!=stored[j].receipt_sha256 or cp.resource!=stored[j].resource:raise RuntimeError("actual owner timeline checkpoint mismatch")
        try:ResourceOwnerTimelineReader(m,blob,tuple(reversed(partials)),scope,d).frame(0)
        except ValueError:pass
        else:raise RuntimeError("actual wrong partial checkpoint accepted")
        # Partial native trees are not compressed. Count tensor payload once
        # per snapshot and distinguish from resource series.
        def tensor_bytes(v,seen):
            if isinstance(v,torch.Tensor):
                if id(v) in seen:return 0
                seen.add(id(v));return v.numel()*v.element_size()
            if isinstance(v,dict):return sum(tensor_bytes(x,seen) for x in v.values())
            if isinstance(v,list):return sum(tensor_bytes(x,seen) for x in v)
            return 0
        history=TensorTreeHistory(compress_metadata=True);t0=time.perf_counter_ns()
        for v in partials:history.append(v)
        partial_blob=history.pack();history_encode_ns=time.perf_counter_ns()-t0
        t0=time.perf_counter_ns();pr=TensorTreeHistoryReader(partial_blob,hashlib.sha256(partial_blob).hexdigest());recovered=tuple(pr.frame(j) for j in range(len(partials)));history_decode_ns=time.perf_counter_ns()-t0
        complete=ResourceOwnerTimelineReader(m,blob,recovered,scope,d)
        for j in reversed(range(len(stored))):
            if complete.frame(j).full_sha256!=stored[j].full_sha256:raise RuntimeError("actual complete compressed owner history mismatch")
        # Actual later native continuation from the terminal archived checkpoint
        # through both ordinary restored reference and deduplicated full tree.
        # Equal-format independent full checkpoints versus cross-frame full
        # deduplication, and split owner resource trajectory.
        full_history=TensorTreeHistory(compress_metadata=True);independent_bytes=0;independent_encode_ns=0;full_frames=[]
        for z in stored:
            fr=reconstruct(z,scope,z.receipt_sha256);full_frames.append(fr)
            t0=time.perf_counter_ns();one=TensorTreeHistory(compress_metadata=True);one.append(fr);single=one.pack();independent_encode_ns+=time.perf_counter_ns()-t0;independent_bytes+=len(single)
            check=TensorTreeHistoryReader(single,hashlib.sha256(single).hexdigest()).frame(0)
            if data_sha256(check)!=z.full_sha256:raise RuntimeError("actual independent full frame mismatch")
        t0=time.perf_counter_ns()
        for fr in full_frames:full_history.append(fr)
        full_blob=full_history.pack();full_history_encode_ns=time.perf_counter_ns()-t0
        t0=time.perf_counter_ns();fullreader=TensorTreeHistoryReader(full_blob,hashlib.sha256(full_blob).hexdigest())
        for j in reversed(range(len(stored))):
            if data_sha256(fullreader.frame(j))!=stored[j].full_sha256:raise RuntimeError("actual full deduplicated frame mismatch")
        full_history_decode_ns=time.perf_counter_ns()-t0
        zfinal=complete.frame(len(stored)-1);restore_into(b,zfinal,scope,zfinal.receipt_sha256)
        full_receiver=GenesisSynapse(x.shape[1],width,USSynapseCfg(density=.35),seed=seed)
        load_runtime_tree(full_receiver,fullreader.frame(len(stored)-1),_reuse_current_tensors=True,_remove_missing_attributes=True)
        p=x[-1].clamp(0,.7)
        if not torch.equal(a.drive(p[None]).view(torch.int32),b.drive(p[None]).view(torch.int32)) or not torch.equal(a.drive(p[None]).view(torch.int32),full_receiver.drive(p[None]).view(torch.int32)):raise RuntimeError("compressed owner future drive mismatch")
        for syn in (a,b,full_receiver):syn.advance_time(1.,s_pre=p,decay_weights=False,plasticity_enabled=False)
        if data_sha256(export_runtime_tree(a))!=data_sha256(export_runtime_tree(b)) or data_sha256(export_runtime_tree(a))!=data_sha256(export_runtime_tree(full_receiver)):raise RuntimeError("compressed owner future native state mismatch")
        manifest_raw=json.dumps(m,separators=(",",":")).encode();manifest_z=zlib.compress(manifest_raw)
        if data_sha256(json.loads(zlib.decompress(manifest_z)))!=d:raise RuntimeError("actual compressed owner manifest mismatch")
        series=dict(compressed_manifest_bytes=len(manifest_z),split_compressed_manifest_bytes=len(partial_blob)+len(blob)+len(manifest_z),independent_full_bytes=independent_bytes,independent_full_encode_ns=independent_encode_ns,full_history_bytes=len(full_blob),full_history_encode_ns=full_history_encode_ns,full_history_decode_ns=full_history_decode_ns,full_history_unique_tensors=len(full_history.records),split_complete_bytes=len(partial_blob)+len(blob)+len(json.dumps(m,separators=(",",":"))),partial_history_bytes=len(partial_blob),partial_unique_tensors=len(history.records),partial_total_local_tensors=sum(len(f["local_keys"]) for f in history.frames),partial_history_encode_ns=history_encode_ns,partial_history_decode_ns=history_decode_ns,extra_future_native_ticks=1,frames=len(stored),resource_raw_archive_bytes=sum(len(v.resource) for v in stored),independent_zlib_bytes=sum(len(zlib.compress(v.resource)) for v in stored),series_bytes=len(blob),manifest_bytes=len(json.dumps(m,separators=(",",":"))),partial_tensor_bytes=sum(tensor_bytes(v,set()) for v in partials),random_decode_ns=decode_ns)
        results.append(dict(index=name,series=series,checkpoint_tick=cut,post_morph_checkpoint_tick=middle,post_morph_resource_bytes=len(z2.resource),post_morph_capture_ns=postcap_ns,post_morph_restore_ns=postrestore_ns,wrong_resource_refused=True,actual_native_aging_ms=25,future_native_ticks=future,resource_raw_bytes=full["attributes"]["u_syn"].numel()*4,resource_archive_bytes=len(z.resource),split_capture_ns=cap_ns,split_restore_ns=split_restore_ns,dense_restore_ns=dense_restore_ns,actual_morph_prune=ma[0],actual_morph_sprout=ma[1],wrong_scope_refused=True,full_native_state_exact=True))
    return dict(seed=seed,width=width,records=results)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");a=q.parse_args()
    torch.set_num_threads(1);prior=json.loads(a.matched_inventory.read_text());m=(aud if a.acoustic else vis).manifest(a.assets)
    if m!=prior["asset_hashes"]:raise RuntimeError("asset drift")
    streams=[]
    if a.acoustic:
        import h5py
        file=h5py.File(a.assets/"shd_train.h5","r")
    else:file=zipfile.ZipFile(a.assets/"Train.zip")
    with file as f:
        for rec in prior["inventory"][:16]:
            idx=rec["index"]
            if a.acoustic:
                x,total,cropped=aud.event_bins(f["spikes/times"][idx],f["spikes/units"][idx])
                if cropped:raise RuntimeError("crop")
            else:
                raw=f.read(idx);x,rc=vis.event_bins(raw)
                if hashlib.sha256(raw).hexdigest()!=rec["sha256"] or rc["cropped"]:raise RuntimeError("source drift")
            if data_sha256(x)!=rec["input_sha256"]:raise RuntimeError("input drift")
            streams.append((idx,x))
    runs=[run(streams,4597,64),run(streams,4603,128)]
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);s=dict(runs=runs,release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print([(r["width"],len(r["records"])) for r in runs])
if __name__=="__main__":main()
