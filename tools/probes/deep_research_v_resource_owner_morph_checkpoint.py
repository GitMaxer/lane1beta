#!/usr/bin/env python3
"""Actual native resource-owner split checkpoint across real aged prune/rebirth and future clocks."""
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
import torch
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_sparse_eligibility_receipt as vis,deep_research_v_shd_sparse_eligibility_receipt as aud
from tools.probes.deep_research_v_compact_morph_checkpoint import morph
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.research.resource_owner_checkpoint import capture,restore_into
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(streams,seed,width):
    results=[]
    for name,x in streams[:16]:
        a=GenesisSynapse(x.shape[1],width,USSynapseCfg(density=.35),seed=seed);b=GenesisSynapse(x.shape[1],width,USSynapseCfg(density=.35),seed=seed)
        for s in (a,b):s.externally_clocked=True;s.learning_enabled=False
        scope=data_sha256((seed,name,data_sha256(export_runtime_tree(a))));cut=len(x)//3;middle=2*len(x)//3
        for i,p in enumerate(x[:cut]):
            a.glutamine_rate=(1.,2.,16.,.01)[i%4];a.advance_time((1.,.1,5.,1e-7)[i%4],s_pre=p.clamp(0,.7),decay_weights=False,plasticity_enabled=False)
        full=export_runtime_tree(a);t=time.perf_counter_ns();z=capture(a,scope);cap_ns=time.perf_counter_ns()-t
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
        for syn in (a,b):
            syn.learning_enabled=True;syn.advance_time(25.,s_pre=torch.zeros(x.shape[1]),decay_weights=False,plasticity_enabled=True,spend_resource=False);syn.learning_enabled=False
        ma=morph(a,seed+7);mb=morph(b,seed+7)
        if ma!=mb or data_sha256(export_runtime_tree(a))!=data_sha256(export_runtime_tree(b)):raise RuntimeError("actual future native morphology drift")
        if ma[0]+ma[1]<1:raise RuntimeError("actual morphology made no edge changes")
        t=time.perf_counter_ns();z2=capture(a,scope);postcap_ns=time.perf_counter_ns()-t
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
        results.append(dict(index=name,checkpoint_tick=cut,post_morph_checkpoint_tick=middle,post_morph_resource_bytes=len(z2.resource),post_morph_capture_ns=postcap_ns,post_morph_restore_ns=postrestore_ns,wrong_resource_refused=True,actual_native_aging_ms=25,future_native_ticks=future,resource_raw_bytes=full["attributes"]["u_syn"].numel()*4,resource_archive_bytes=len(z.resource),split_capture_ns=cap_ns,split_restore_ns=split_restore_ns,dense_restore_ns=dense_restore_ns,actual_morph_prune=ma[0],actual_morph_sprout=ma[1],wrong_scope_refused=True,full_native_state_exact=True))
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
