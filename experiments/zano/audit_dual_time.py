"""Wave 36: exhaustive per-tick CPU parity, event controls, measured replay cost."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from dual_time import Epoch,TraceSegment

ROOT=Path(__file__).resolve().parents[2]
SEEDS=(36,71,109)
N=(8,32,128)
PROFILES=("dense","mixed","silent")
H=128
ACH=(.0,2.,.5,2.)


def pure():
    max_error=max_fraction=0.
    for seed in range(64):
        rng=np.random.default_rng(seed)
        x=rng.uniform(0,8,(3,32)).astype(np.float32)
        d=rng.uniform(0,2,x.shape).astype(np.float32)
        s=TraceSegment(x,d,H)
        for t in range(1,H+1):
            x=np.clip(x*np.float32(.85)+d,0,8)
            e=abs(s.at(t)-x)
            b=s.fp32_bound(t)
            assert np.all(e<=b)
            max_error=max(max_error,float(e.max()))
            max_fraction=max(max_fraction,float((e/b).max()))
    return dict(cases=64,prefixes=64*H,max_error=max_error,max_bound_fraction=max_fraction)


def native():
    sys.path.insert(0,str(ROOT))
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    from native_dual_time import HeldInput,replay
    torch.set_num_threads(1)

    def inputs(seed,n,profile):
        rng=np.random.default_rng(seed+100)
        out=[]
        for i,ach in enumerate(ACH):
            if profile=="dense":
                spikes=rng.uniform(.8,1,(2,1,n))
                release=2.
            elif profile=="mixed":
                spikes=rng.uniform(.1,1,(2,1,n))*(rng.random((2,1,n))<.25)
                release=1.
            else:
                spikes=np.zeros((2,1,n))
                if i==2: spikes[0,0,n//2]=1.
                release=1.
            chemistry=torch.tensor([[1.,0.,0.],[.85,.05,0.]])
            if i==1: chemistry[0,0]=.45
            out.append(HeldInput(Epoch(i*H,(i+1)*H),torch.tensor(spikes,dtype=torch.float32),
                                 torch.tensor([.55,.45]),chemistry,ach,release))
        return out

    def owner(seed,n):
        rng=np.random.default_rng(seed)
        o=CorticalSynapticMesh(2,n,seed=seed,connections_per_source=3)
        o.population_state=torch.tensor(rng.uniform(0,2,(1,n)),dtype=torch.float32)
        # Nonzero historical traces test both growth and decay.
        o.eligibility.copy_(torch.tensor(rng.uniform(0,8,o.eligibility.shape),dtype=torch.float32))
        o.recurrent_eligibility.copy_(torch.tensor(rng.uniform(0,8,o.recurrent_eligibility.shape),
                                                 dtype=torch.float32))
        return o

    def assert_owner(a,b):
        for name in ("population_state","eligibility","recurrent_eligibility","zone_targets",
                     "zone_connection_weights","recurrent_targets","recurrent_connection_weights"):
            x,y=getattr(a,name),getattr(b,name)
            if x.dtype==torch.float32:
                assert torch.equal(x.view(torch.int32),y.view(torch.int32)),name
            else:
                assert torch.equal(x,y),name
        for name in ("last_tick_id","total_steps","total_updates","last_update_norm","last_telemetry"):
            assert getattr(a,name)==getattr(b,name),name

    def parity(a,b):
        assert len(a.frames)==len(b.frames)
        for x,y in zip(a.frames,b.frames):
            for name in ("activity","winner_zone","final_source","local_chemical_gain",
                         "ne_surprise_gain_by_zone","zonal_eligibility","recurrent_eligibility"):
                u,v=getattr(x,name),getattr(y,name)
                if u.dtype==torch.float32:
                    assert torch.equal(u.view(torch.int32),v.view(torch.int32)),(x.tick_id,name)
                else:
                    assert torch.equal(u,v),(x.tick_id,name)
            for name in ("tick_id","global_release_gain","recurrent_retention","telemetry"):
                assert getattr(x,name)==getattr(y,name),(x.tick_id,name)
        assert_owner(a.owner,b.owner)

    rows=[]
    for seed in SEEDS:
        for n in N:
            for profile in PROFILES:
                initial=owner(seed,n); untouched=owner(seed,n)
                schedule=inputs(seed,n,profile)
                full=replay(initial,schedule,capture=True)
                fast=replay(initial,schedule,enabled=True,capture=True,check_analytic=True)
                parity(full,fast)
                assert_owner(initial,untouched)
                assert full.native_calls==H*len(ACH)
                assert fast.native_calls+fast.trace_only_ticks==full.native_calls
                assert len(fast.frames)==full.native_calls
                assert all(e["native_calls"]>=1 for e in fast.epoch_receipts)
                rows.append(dict(seed=seed,n=n,profile=profile,full_ticks=full.native_calls,
                                 native_calls=fast.native_calls,trace_only_ticks=fast.trace_only_ticks,
                                 epochs=fast.epoch_receipts,analytic_error=fast.analytic_max_error,
                                 analytic_fraction=fast.analytic_max_bound_fraction))

    # Deliberate fixed state followed by a new input and then a chemistry change.
    # No access to future inputs within either epoch. Every event wakes owner.
    initial=CorticalSynapticMesh(2,8,seed=36,connections_per_source=1)
    initial.zone_targets.copy_(torch.arange(8).view(1,8,1).expand(2,-1,-1))
    state=torch.tensor([[1.,0.,0.],[1.,0.,0.]])
    quiet=torch.zeros(2,1,8); pulse=quiet.clone(); pulse[0,0,3]=1.
    schedules=[HeldInput(Epoch(0,8),quiet,torch.ones(2),state,.5,1.),
               HeldInput(Epoch(8,16),pulse,torch.ones(2),state,.5,1.),
               HeldInput(Epoch(16,24),pulse,torch.ones(2),state,2.,.1)]
    f=replay(initial,schedules,capture=True)
    s=replay(initial,schedules,enabled=True,capture=True,check_analytic=True)
    parity(f,s)
    assert s.epoch_receipts[0]["trace_only_ticks"]==7
    assert float(s.frames[8].activity[0,3])==1.
    assert s.epoch_receipts[1]["native_calls"]>=1 and s.epoch_receipts[2]["native_calls"]>=1
    assert s.frames[7].final_source[0,3]!=s.frames[8].final_source[0,3]
    assert not torch.equal(s.frames[15].activity,s.frames[16].activity)
    # A tiny nonzero residual is not a bitwise fixed point.
    initial.population_state.fill_(.0001)
    slow=[HeldInput(Epoch(0,5),quiet,torch.ones(2),state,2.,1.)]
    b=replay(initial,slow,capture=True)
    c=replay(initial,slow,enabled=True,capture=True)
    parity(b,c)
    assert c.trace_only_ticks==0 and c.native_calls==5
    try:
        replay(initial,[schedules[0],schedules[2]],enabled=True)
        raise AssertionError("event gap accepted")
    except ValueError:
        pass

    # End-point-only cost includes identical seal/deepcopy for both modes.
    # Compare three interleaved repetitions on every profile; no capture or
    # analytic observation overhead; do not time the exhaustive parity audit.
    timing=[]
    for profile in PROFILES:
        initial=owner(36,128); schedule=inputs(36,128,profile)
        times={False:[],True:[]}
        for rep in range(3):
            result={}
            for mode in ((False,True) if rep%2==0 else (True,False)):
                start=time.perf_counter()
                result[mode]=replay(initial,schedule,enabled=mode)
                times[mode].append(time.perf_counter()-start)
            assert_owner(result[False].owner,result[True].owner)
        base=float(np.median(times[False])); fast=float(np.median(times[True]))
        timing.append(dict(profile=profile,full_seconds=base,dual_seconds=fast,
                           speedup=base/fast,native_calls=result[True].native_calls,
                           total_ticks=result[False].native_calls))
    summary=dict(cases=len(rows),full_ticks=sum(r["full_ticks"] for r in rows),
                 native_calls=sum(r["native_calls"] for r in rows),
                 trace_only_ticks=sum(r["trace_only_ticks"] for r in rows),
                 exact_frame_parity_cases=len(rows),exact_owner_parity_cases=len(rows),
                 analytic_max_error=max(r["analytic_error"] for r in rows),
                 analytic_max_bound_fraction=max(r["analytic_fraction"] for r in rows),
                 epochs_admitted=sum(e["admitted_at"] is not None for r in rows for e in r["epochs"]),
                 epochs_total=len(rows)*len(ACH),
                 profiles=[{"profile":p,"full_ticks":sum(r["full_ticks"] for r in rows if r["profile"]==p),
                            "trace_only_ticks":sum(r["trace_only_ticks"] for r in rows if r["profile"]==p),
                            "admitted":sum(e["admitted_at"] is not None for r in rows if r["profile"]==p for e in r["epochs"])}
                           for p in PROFILES])
    return dict(summary=summary,cases=rows,endpoint_timing=timing,
                event_control={"quiet_trace_only_ticks":s.epoch_receipts[0]["trace_only_ticks"],
                               "late_pulse_activity":float(s.frames[8].activity[0,3]),
                               "chemistry_event_changed_activity":True,
                               "tiny_residual_native_calls":c.native_calls,"schedule_gap_rejected":True})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference-only",action="store_true")
    args=parser.parse_args()
    report={"scope":"disposable CPU Mesh replay; no live owner, trainer, external physiology or generation",
            "pure_trace":pure()}
    if not args.reference_only: report["native"]=native()
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":main()
