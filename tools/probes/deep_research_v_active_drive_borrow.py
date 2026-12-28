#!/usr/bin/env python3
"""Matched actual source and native pool local borrower, 3 demand rates."""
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
from ziwago.research.compact_only_synapse import CompactOnlySynapse
from ziwago.research.active_drive_borrow import ActiveDriveBorrow
from ziwago.research.packed_resource_seed import direct_seed
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(x,seed,width,period,fast_seed=False):
    a=GenesisSynapse(512,width,USSynapseCfg(density=.25),seed=seed);b=GenesisSynapse(512,width,USSynapseCfg(density=.25),seed=seed)
    for s in (a,b):
        s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=16.
        idx=s.mask.nonzero()[:16];s.u_syn[idx[:,0],idx[:,1]]=.7
    t=time.perf_counter_ns();o=CompactOnlySynapse(b,reuse_state=direct_seed(b.u_syn,b.mask)) if fast_seed else CompactOnlySynapse(b);d=ActiveDriveBorrow(b,o);open_ns=time.perf_counter_ns()-t
    pa=USNeuronPool(width,USNeuronCfg(stochastic=False));pb=USNeuronPool(width,USNeuronCfg(stochastic=False));pa.reset_state(1);pb.reset_state(1);z=torch.zeros(1,width)
    na=nb=ca=cb=borrow_native=borrow_candidate=spikes=refusals=0
    for i,p in enumerate(x):
        demand=period>0 and i%period==0
        def native():
            t=time.perf_counter_ns();v=a.drive(p[None]);mid=time.perf_counter_ns();w=a.borrow_drive_weight() if demand else None;end=time.perf_counter_ns()
            return v,w,mid-t,end-mid
        def candidate():
            t=time.perf_counter_ns();v=d.drive(p[None]);mid=time.perf_counter_ns();w=d.borrow() if demand else None;end=time.perf_counter_ns()
            return v,w,mid-t,end-mid
        if i%2:bb,wb,dtb,btb=candidate();aa,wa,dta,bta=native()
        else:aa,wa,dta,bta=native();bb,wb,dtb,btb=candidate()
        na+=dta;nb+=dtb;borrow_native+=bta;borrow_candidate+=btb
        if not torch.equal(aa.view(torch.int32),bb.view(torch.int32)) or demand and not torch.equal(wa.view(torch.int32),wb.view(torch.int32)):raise RuntimeError("actual drive/borrow parity")
        sa=pa.step(aa,z,z,capture_refractory_dwell=True);sb=pb.step(bb,z,z,capture_refractory_dwell=True)
        if not torch.equal(sa.s,sb.s) or not torch.equal(pa.v_s.view(torch.int32),pb.v_s.view(torch.int32)):raise RuntimeError("native pool mismatch")
        spikes+=int(sa.s.sum());pre=p.clamp(0,.35)
        t=time.perf_counter_ns();a.advance_time(1.,s_pre=pre,s_post=sa.s[0],decay_weights=False,plasticity_enabled=False);ca+=time.perf_counter_ns()-t
        t=time.perf_counter_ns();d.advance(1.,pre,sb.s[0]);cb+=time.perf_counter_ns()-t
        if not torch.equal(a.u_syn.view(torch.int32),o.audit_resource().view(torch.int32)):raise RuntimeError("resource mismatch")
        try:d.borrow()
        except RuntimeError:refusals+=1
        else:raise RuntimeError("stale borrow")
    t=time.perf_counter_ns();d.close();o.close();close_ns=time.perf_counter_ns()-t
    return dict(width=width,period=period,ticks=len(x),drives=d.drives,full=d.full,sparse=d.sparse,borrows=d.borrows,materializations=d.materializations,stale_refusals=refusals,spikes=spikes,open_ns=open_ns,close_ns=close_ns,native_drive_ns=na,candidate_drive_ns=nb,native_borrow_ns=borrow_native,candidate_borrow_ns=borrow_candidate,native_clock_ns=ca,candidate_clock_ns=cb)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");q.add_argument("--fast-seed",action="store_true");a=q.parse_args()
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
                    for period in (0,8,1):rows.append(dict(seed=u["seed"],index=idx,**run(x,u["seed"],width,period,a.fast_seed)))
            print(u["seed"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(**prior,matched_source=str(a.matched_inventory),repeat_source_intentional=True),indent=2)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    groups={}
    for width in (256,512):
        for period in (0,8,1):
            v=[r for r in rows if r["width"]==width and r["period"]==period];s={k:sum(r[k] for r in v) for k in v[0] if k not in ("width","period","index","seed")};s["native_total_ns"]=sum(s[k] for k in ("native_drive_ns","native_clock_ns","native_borrow_ns"));s["candidate_total_ns"]=sum(s[k] for k in ("candidate_drive_ns","candidate_clock_ns","candidate_borrow_ns","open_ns","close_ns"));groups[f"{width}:{period}"]=s
    s=dict(fast_seed=a.fast_seed,groups=groups,actual_native_clock_calls=2*sum(r["ticks"] for r in rows),actual_native_pool_ticks=2*sum(r["ticks"] for r in rows),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
