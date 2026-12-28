#!/usr/bin/env python3
"""Actual native PDSR sensor + soma + contact receipt, selected rows only."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_wide_compact_active_drive as vis
from tools.probes import deep_research_v_shd_wide_compact_active_drive as aud
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.pdsr_lazy_projection import PDSRLazyProjection,contact_view
from ziwago.cortex.cell_contacts import spike_contacts
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(x,seed,width,telemetry):
    a=GenesisSynapse(512,width,USSynapseCfg(density=.25),seed=seed);b=GenesisSynapse(512,width,USSynapseCfg(density=.25),seed=seed)
    for s in (a,b):
        s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=16.;s.enable_block_sparse=True;s.collect_telemetry=telemetry
        idx=s.mask.nonzero()[:16];s.u_syn[idx[:,0],idx[:,1]]=.7
    d=PDSRLazyProjection(b);pa=USNeuronPool(width,USNeuronCfg(stochastic=False));pb=USNeuronPool(width,USNeuronCfg(stochastic=False));pa.reset_state(1);pb.reset_state(1);z=torch.zeros(1,width)
    na=nb=ca=cb=ba=bbn=spikes=contacts=contact_nnz=0
    for i,p in enumerate(x):
        h1=(pa.v_a-pa.cfg.e_l)/20.;h2=(pb.v_a-pb.cfg.e_l)/20.
        def native():
            t=time.perf_counter_ns();v,g=a.drive(p[None],h1,return_transmission_gate=True);return v,g,time.perf_counter_ns()-t
        def candidate():
            t=time.perf_counter_ns();v,g=d.drive(p[None],h2,return_transmission_gate=True);return v,g,time.perf_counter_ns()-t
        if i%2:bb,gb,dtb=candidate();aa,ga,dta=native()
        else:aa,ga,dta=native();bb,gb,dtb=candidate()
        na+=dta;nb+=dtb
        if not torch.equal(aa.view(torch.int32),bb.view(torch.int32)) or any(not torch.equal(q,r) for q,r in zip(ga,gb)):raise RuntimeError("actual drive/gate mismatch")
        sa=pa.step(aa,z,z,capture_refractory_dwell=True);sb=pb.step(bb,z,z,capture_refractory_dwell=True)
        if not torch.equal(sa.s,sb.s) or not torch.equal(pa.v_s.view(torch.int32),pb.v_s.view(torch.int32)):raise RuntimeError("native pool mismatch")
        def native_contacts():
            t=time.perf_counter_ns()
            try:w=a.borrow_drive_weight()
            except RuntimeError:
                if aa.count_nonzero():raise
                w=a.w_slow
            r=spike_contacts(p[None],sa.s,w,aa,ga);return r,time.perf_counter_ns()-t
        def candidate_contacts():
            t=time.perf_counter_ns()
            try:w=contact_view(d)
            except RuntimeError:
                if bb.count_nonzero():raise
                w=b.w_slow
            r=spike_contacts(p[None],sb.s,w,bb,gb);return r,time.perf_counter_ns()-t
        if i%2:r2,t2=candidate_contacts();r1,t1=native_contacts()
        else:r1,t1=native_contacts();r2,t2=candidate_contacts()
        ba+=t1;bbn+=t2
        if not torch.equal(r1[0],r2[0]) or not torch.equal(r1[1].view(torch.int32),r2[1].view(torch.int32)):raise RuntimeError("actual native contact mismatch")
        contacts+=len(r1[0]);contact_nnz+=int(r1[1].count_nonzero());spikes+=int(sa.s.sum());pre=p.clamp(0,.35)
        t=time.perf_counter_ns();a.advance_time(1.,s_pre=pre,s_post=sa.s[0],decay_weights=False,plasticity_enabled=False);ca+=time.perf_counter_ns()-t
        t=time.perf_counter_ns();d.invalidate();b.advance_time(1.,s_pre=pre,s_post=sb.s[0],decay_weights=False,plasticity_enabled=False);cb+=time.perf_counter_ns()-t
        if not torch.equal(a.u_syn.view(torch.int32),b.u_syn.view(torch.int32)):raise RuntimeError("resource mismatch")
    return dict(width=width,telemetry=telemetry,ticks=len(x),spikes=spikes,contacts=contacts,contact_nnz=contact_nnz,native_drive_ns=na,candidate_drive_ns=nb,native_contacts_ns=ba,candidate_contacts_ns=bbn,native_clock_ns=ca,candidate_clock_ns=cb,**{k:getattr(d,k) for k in ("drives","positions","full_positions","projections","silent_refusals","contact_borrows","contact_rows","contact_materialized_positions")})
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
                    for telemetry in (False,True):rows.append(dict(seed=u["seed"],index=idx,**run(x,u["seed"],width,telemetry)))
            print(u["seed"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(**prior,matched_source=str(a.matched_inventory),repeat_source_intentional=True),indent=2)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    groups={}
    for width in (256,512):
        for telemetry in (False,True):
            v=[r for r in rows if r["width"]==width and r["telemetry"]==telemetry];s={k:sum(r[k] for r in v) for k in v[0] if k not in ("width","telemetry","index","seed")};s["native_total_ns"]=sum(s[k] for k in ("native_drive_ns","native_clock_ns","native_contacts_ns"));s["candidate_total_ns"]=sum(s[k] for k in ("candidate_drive_ns","candidate_clock_ns","candidate_contacts_ns"));groups[f"{width}:{telemetry}"]=s
    s=dict(groups=groups,actual_native_clock_calls=2*sum(r["ticks"] for r in rows),actual_native_pool_ticks=2*sum(r["ticks"] for r in rows),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
