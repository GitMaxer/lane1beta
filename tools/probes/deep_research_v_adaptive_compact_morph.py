#!/usr/bin/env python3
"""Actual native morphology with direct checked compact seed and one-way fallback."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_wide_compact_active_drive as vis
from tools.probes import deep_research_v_shd_wide_compact_active_drive as aud
from tools.probes.deep_research_v_compact_morph_checkpoint import morph,tensors
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.compact_only_synapse import CompactOnlySynapse
from ziwago.research.active_drive_borrow import ActiveDriveBorrow
from ziwago.research.packed_resource_seed import direct_seed
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(x,seed,width,budget):
    a=GenesisSynapse(512,width,USSynapseCfg(density=.35),seed=seed);b=GenesisSynapse(512,width,USSynapseCfg(density=.35),seed=seed)
    for s in (a,b):s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=16.
    open_ns=close_ns=0
    def open_owner():
        t=time.perf_counter_ns()
        try:state=direct_seed(b.u_syn,b.mask,max_fraction=budget);o=CompactOnlySynapse(b,reuse_state=state);return o,ActiveDriveBorrow(b,o),time.perf_counter_ns()-t
        except ValueError:return None,None,time.perf_counter_ns()-t
    o,d,dt=open_owner();open_ns+=dt;initial_admitted=o is not None
    pa=USNeuronPool(width,USNeuronCfg(stochastic=False));pb=USNeuronPool(width,USNeuronCfg(stochastic=False));pa.reset_state(1);pb.reset_state(1);z=torch.zeros(1,width)
    na=nb=ca=cb=ma=mb=spikes=compact_ticks=0;transitions=[];resource_bytes=[]
    for i,p in enumerate(x):
        pre=p.clamp(0,.35)
        def native():
            t=time.perf_counter_ns();v=a.drive(p[None]);return v,time.perf_counter_ns()-t
        def candidate():
            t=time.perf_counter_ns();v=d.drive(p[None]) if d else b.drive(p[None]);return v,time.perf_counter_ns()-t
        if i%2:bb,dtb=candidate();aa,dta=native()
        else:aa,dta=native();bb,dtb=candidate()
        na+=dta;nb+=dtb
        if not torch.equal(aa.view(torch.int32),bb.view(torch.int32)):raise RuntimeError("actual drive mismatch")
        sa=pa.step(aa,z,z,capture_refractory_dwell=True);sb=pb.step(bb,z,z,capture_refractory_dwell=True)
        if not torch.equal(sa.s,sb.s) or not torch.equal(pa.v_s.view(torch.int32),pb.v_s.view(torch.int32)):raise RuntimeError("native pool mismatch")
        spikes+=int(sa.s.sum());t=time.perf_counter_ns();a.advance_time(1.,s_pre=pre,s_post=sa.s[0],decay_weights=False,plasticity_enabled=False);ca+=time.perf_counter_ns()-t
        t=time.perf_counter_ns()
        if d:d.advance(1.,pre,sb.s[0])
        else:b.advance_time(1.,s_pre=pre,s_post=sb.s[0],decay_weights=False,plasticity_enabled=False)
        cb+=time.perf_counter_ns()-t;compact_ticks+=o is not None
        u=o.audit_resource() if o else b.u_syn
        if not torch.equal(a.u_syn.view(torch.int32),u.view(torch.int32)):raise RuntimeError("actual resource mismatch")
        resource_bytes.append(o.state.storage() if o else u.numel()*4)
        if i in (len(x)//3-1,2*len(x)//3-1):
            was_compact=o is not None
            if o:
                t=time.perf_counter_ns();d.close();o.close();close_ns+=time.perf_counter_ns()-t;o=d=None
            old=b.mask.clone()
            def native_morph(s):
                t=time.perf_counter_ns();s.learning_enabled=True;s.advance_time(25.,s_pre=torch.zeros(512),decay_weights=False,plasticity_enabled=True,spend_resource=False);s.learning_enabled=False
                receipt=morph(s,seed+i);return receipt,time.perf_counter_ns()-t
            ra,ta=native_morph(a);rb,tb=native_morph(b);ma+=ta;mb+=tb
            if ra!=rb or not torch.equal(a.mask,b.mask):raise RuntimeError("native morphology mismatch")
            va=tensors(a);vb=tensors(b)
            if va.keys()!=vb.keys() or any(not torch.equal(va[k],vb[k]) for k in va):raise RuntimeError("actual post-morph tensor mismatch")
            # capture realized receipt; no state approximation and no reentry after fallback
            idx=torch.tensor(rb[2],dtype=torch.int64).unique()
            same=int((old.flatten()[idx] & b.mask.flatten()[idx]).sum())
            if was_compact:o,d,dt=open_owner();open_ns+=dt
            transitions.append(dict(tick=i,prune=rb[0],sprout=rb[1],same_final_reset_edges=same,was_compact=was_compact,reopened=o is not None,bytes=o.state.storage() if o else b.u_syn.numel()*4))
    if o:
        t=time.perf_counter_ns();d.close();o.close();close_ns+=time.perf_counter_ns()-t
    return dict(width=width,budget=budget,ticks=len(x),spikes=spikes,initial_admitted=initial_admitted,compact_ticks=compact_ticks,resource_byte_ticks=sum(resource_bytes),dense_byte_ticks=len(x)*width*512*4,native_drive_ns=na,candidate_drive_ns=nb,native_clock_ns=ca,candidate_clock_ns=cb,native_morph_ns=ma,candidate_morph_ns=mb,open_ns=open_ns,close_ns=close_ns,transitions=transitions)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");a=q.parse_args()
    torch.set_num_threads(1);prior=json.loads(a.matched_inventory.read_text());m=(aud if a.acoustic else vis).manifest(a.assets)
    if m!=prior["asset_hashes"]:raise ValueError("manifest mismatch")
    if a.acoustic:
        import h5py
        file=h5py.File(a.assets/"shd_train.h5","r")
    else:file=zipfile.ZipFile(a.assets/"Train.zip")
    rows=[]
    with file as f:
        for u in prior["runs"]:
            for rec in u["inventory"]:
                idx=rec["index"]
                if a.acoustic:x,rc=aud.event_bins(f["spikes/times"][idx],f["spikes/units"][idx])
                else:
                    raw=f.read(idx)
                    if hashlib.sha256(raw).hexdigest()!=rec["sha256"]:raise RuntimeError("raw drift")
                    x,rc=vis.event_bins(raw)
                if rc["cropped"] or data_sha256(x)!=rec["input_sha256"]:raise RuntimeError("source drift")
                for width in (256,512):
                    for budget in (.02,.1,.35):rows.append(dict(seed=u["seed"],index=idx,**run(x,u["seed"],width,budget)))
            print(u["seed"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(**prior,matched_source=str(a.matched_inventory),repeat_source_intentional=True),indent=2)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    groups={}
    for width in (256,512):
        for budget in (.02,.1,.35):
            v=[r for r in rows if r["width"]==width and r["budget"]==budget];s={k:sum(r[k] for r in v) for k in v[0] if k not in ("width","budget","index","seed","transitions")};s["native_total_ns"]=sum(s[k] for k in ("native_drive_ns","native_clock_ns","native_morph_ns"));s["candidate_total_ns"]=sum(s[k] for k in ("candidate_drive_ns","candidate_clock_ns","candidate_morph_ns","open_ns","close_ns"));t=[t for r in v for t in r["transitions"]];s.update({k:sum(x[k] for x in t) for k in ("prune","sprout","same_final_reset_edges","reopened")});groups[f"{width}:{budget}"]=s
    s=dict(groups=groups,actual_native_clock_calls=2*sum(r["ticks"]+2 for r in rows),actual_native_pool_ticks=2*sum(r["ticks"] for r in rows),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
