"""Wave 37: no-future exact-witness scheduling on disposable native Mesh.
Compare full, every-tick witness (Wave36), fixed cadence, metabolic.
All logical ticks and exact FP32 trace arithmetic remain represented.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from dual_time import Epoch
from metabolic_scheduler import ComputePolicy,Observation,ProbeScheduler

ROOT=Path(__file__).resolve().parents[2]
SEEDS=(43,89,137)  # independent confirmation after budget-reservation fix
WIDTHS=(8,32,128)
PROFILES=("dense","mixed","quiet","switching")
LENGTHS=(48,96,128,192)
ACH=(.0,2.,.5,2.)
MODES=("full","always","periodic","metabolic","reserved")
MET=ComputePolicy()
RES=ComputePolicy(mode="metabolic_reserved")
PER=ComputePolicy(mode="periodic")


def pure():
    checks=admitted=0; total=0
    rng=np.random.default_rng(37)
    for i in range(128):
        h=int(rng.integers(10,257)); hit=int(rng.integers(0,h+1))
        s=ProbeScheduler(MET,Epoch(0,h))
        ret=float(rng.uniform(.35,.92)); gain=float(rng.random()); cov=float(rng.random())
        for t in range(h):
            if s.should_probe(t):
                fixed=t>=hit
                s.record(t,fixed,None if fixed else Observation(ret,gain,cov,ret**(t+1)))
                if fixed:
                    assert t>=hit
                    admitted+=1
                    break
        assert s.count<=MET.max_checks
        checks+=s.count; total+=h
    return dict(cases=128,checks=checks,logical_ticks=total,admitted=admitted,
                scope="synthetic exact-witness schedule, not native performance")


def native():
    sys.path.insert(0,str(ROOT))
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    from native_dual_time import HeldInput,replay
    from adaptive_horizon import HeldMesh,HeldWindow
    torch.set_num_threads(1)

    def inputs(seed,n,profile):
        rng=np.random.default_rng(seed+1000)
        out=[]; start=0
        for i,(ach,h) in enumerate(zip(ACH,LENGTHS)):
            kind=("dense","quiet","mixed","dense")[i] if profile=="switching" else profile
            if kind=="dense":
                spikes=rng.uniform(.7,1.,(2,1,n)); release=2.
            elif kind=="mixed":
                spikes=rng.uniform(.1,1.,(2,1,n))*(rng.random((2,1,n))<.2); release=1.
            else:
                spikes=np.zeros((2,1,n)); release=1.
                if i==2:spikes[1,0,n//2]=1.
            chemistry=torch.tensor([[1.,0.,0.],[.9,.05,0.]])
            if i==1:chemistry[0,:2]=torch.tensor([.4,.15])
            if i==3:chemistry[1,:2]=torch.tensor([.65,.2])
            out.append(HeldInput(Epoch(start,start+h),torch.tensor(spikes,dtype=torch.float32),
                                 torch.tensor([.55,.45]),chemistry,ach,release))
            start+=h
        return out

    def owner(seed,n):
        rng=np.random.default_rng(seed)
        o=CorticalSynapticMesh(2,n,seed=seed,connections_per_source=3)
        o.population_state=torch.tensor(rng.uniform(0,2,(1,n)),dtype=torch.float32)
        o.eligibility.copy_(torch.tensor(rng.uniform(0,8,o.eligibility.shape),dtype=torch.float32))
        o.recurrent_eligibility.copy_(torch.tensor(rng.uniform(0,8,o.recurrent_eligibility.shape),
                                                 dtype=torch.float32))
        return o

    def tensor_equal(x,y):
        if x.dtype==torch.float32:
            return torch.equal(x.view(torch.int32),y.view(torch.int32))
        return torch.equal(x,y)

    def owner_parity(a,b):
        for name in ("population_state","eligibility","recurrent_eligibility","zone_targets",
                     "zone_connection_weights","recurrent_targets","recurrent_connection_weights"):
            assert tensor_equal(getattr(a,name),getattr(b,name)),name
        for name in ("last_tick_id","total_steps","total_updates","last_update_norm","last_telemetry"):
            assert getattr(a,name)==getattr(b,name),name

    def parity(a,b):
        assert len(a.frames)==len(b.frames)
        for x,y in zip(a.frames,b.frames):
            for name in ("activity","winner_zone","final_source","local_chemical_gain",
                         "ne_surprise_gain_by_zone","zonal_eligibility","recurrent_eligibility"):
                assert tensor_equal(getattr(x,name),getattr(y,name)),(x.tick_id,name)
            for name in ("tick_id","global_release_gain","recurrent_retention","telemetry"):
                assert getattr(x,name)==getattr(y,name),(x.tick_id,name)
        owner_parity(a.owner,b.owner)

    def run(initial,schedule,mode,capture=False):
        return replay(initial,schedule,enabled=mode!="full",capture=capture,
                      policy=MET if mode=="metabolic" else RES if mode=="reserved" else PER if mode=="periodic" else None)

    def counts(r):
        admitted=sum(e["admitted_at"] is not None for e in r.epoch_receipts)
        return dict(native_calls=r.native_calls,trace_only_ticks=r.trace_only_ticks,
                    witness_checks=r.witness_checks,admitted=admitted,
                    proxy_net_score=r.trace_only_ticks-MET.check_cost*r.witness_checks-MET.setup_cost*admitted,
                    budget_refusals=sum(e["refusals"].get("budget_exhausted",0) for e in r.epoch_receipts),
                    epochs=r.epoch_receipts)

    rows=[]
    for seed in SEEDS:
        for n in WIDTHS:
            for profile in PROFILES:
                initial=owner(seed,n); untouched=owner(seed,n)
                schedule=inputs(seed,n,profile)
                base=run(initial,schedule,"full",True)
                modes={"full":counts(base)}
                for mode in MODES[1:]:
                    result=run(initial,schedule,mode,True)
                    parity(base,result)
                    assert result.native_calls+result.trace_only_ticks==base.native_calls
                    assert len(result.frames)==base.native_calls
                    assert all(e["native_calls"]>=1 for e in result.epoch_receipts)
                    if mode in ("periodic","metabolic","reserved"):
                        assert all(e["witness_checks"]<=MET.max_checks for e in result.epoch_receipts)
                    modes[mode]=counts(result)
                owner_parity(initial,untouched)
                assert modes["metabolic"]["trace_only_ticks"]<=modes["always"]["trace_only_ticks"]
                assert modes["periodic"]["trace_only_ticks"]<=modes["always"]["trace_only_ticks"]
                assert modes["reserved"]["trace_only_ticks"]<=modes["always"]["trace_only_ticks"]
                rows.append(dict(seed=seed,n=n,profile=profile,modes=modes))

    def summarize(group):
        return {mode:{k:sum(r["modes"][mode][k] for r in group)
                      for k in ("native_calls","trace_only_ticks","witness_checks","admitted",
                                "proxy_net_score","budget_refusals")} for mode in MODES}

    # Controlled chemistry interventions with identical initial state, wiring
    # and spike input. Inspect actual observed features and probe decisions.
    initial=owner(37,32)
    quiet=torch.zeros(2,1,32); dense=torch.ones(2,1,32)
    strong=torch.tensor([[1.,0.,0.],[1.,0.,0.]])
    weak=torch.tensor([[.15,.35,0.],[.15,.35,0.]])
    def control(spikes,chem,ach,mode="metabolic"):
        s=[HeldInput(Epoch(0,128),spikes,torch.ones(2),chem,ach,1.)]
        f=run(initial,s,"full",True)
        m=run(initial,s,mode,True)
        parity(f,m)
        e=m.epoch_receipts[0]
        assert e["probe_gaps"]
        return dict(first_gap=e["probe_gaps"][0],features=e["chemistry_features"],
                    witness_checks=e["witness_checks"],trace_only_ticks=e["trace_only_ticks"])
    ach_low=control(quiet,strong,0.)
    ach_high=control(quiet,strong,2.)
    atp_high=control(dense,strong,2.)
    atp_low=control(dense,weak,2.)
    assert ach_low["first_gap"]<ach_high["first_gap"]
    assert atp_high["first_gap"]<atp_low["first_gap"]
    reserved_controls=dict(ach_low=control(quiet,strong,0.,"reserved"),
                           ach_high=control(quiet,strong,2.,"reserved"),
                           atp_high=control(dense,strong,2.,"reserved"),
                           atp_low=control(dense,weak,2.,"reserved"))
    assert reserved_controls["ach_low"]["first_gap"]<reserved_controls["ach_high"]["first_gap"]
    assert reserved_controls["atp_high"]["first_gap"]<reserved_controls["atp_low"]["first_gap"]

    # Wave35 optional-value receipt can admit a quiet approximate value;
    # Wave37 must still refuse exact reuse when bits differ.
    small=owner(37,8);small.population_state.fill_(.0001)
    z=torch.zeros(2,1,8)
    held=[HeldInput(Epoch(0,5),z,torch.ones(2),strong,2.,1.)]
    f=run(small,held,"full",True)
    m=run(small,held,"metabolic",True)
    parity(f,m)
    mesh=HeldMesh(small.recurrent_targets.tolist(),small.recurrent_connection_weights.tolist(),
                  [0.]*8,f.frames[0].recurrent_retention,arithmetic="fp32_assumed")
    w=HeldWindow(0,5,5,None,True,True,True,"optional_value_only")
    value_receipt=mesh.advise(f.frames[0].activity[0].numpy(),1,w,enabled=True)
    assert value_receipt.allow and m.trace_only_ticks==0 and m.native_calls==5

    # Hard budget and declared break-even cost veto on actual native replay.
    held2=[HeldInput(Epoch(0,64),quiet,torch.ones(2),strong,2.,1.)]
    f=run(initial,held2,"full",True)
    budget=replay(initial,held2,enabled=True,capture=True,policy=ComputePolicy(max_checks=1))
    expensive=replay(initial,held2,enabled=True,capture=True,policy=ComputePolicy(setup_cost=1024))
    parity(f,budget);parity(f,expensive)
    assert budget.witness_checks==1 and budget.trace_only_ticks==0
    assert expensive.witness_checks==0 and expensive.native_calls==64

    # Future pulse/chemistry changes cannot influence preceding decisions.
    schedule=inputs(37,32,"switching")
    alternate=list(schedule)
    h=alternate[1]
    alternate[1]=HeldInput(h.epoch,torch.ones_like(h.spikes),h.zone_weights,h.zone_state,.1,2.)
    a=run(initial,schedule,"metabolic",True);b=run(initial,alternate,"metabolic",True)
    assert a.epoch_receipts[0]==b.epoch_receipts[0]
    for x,y in zip(a.frames[:LENGTHS[0]],b.frames[:LENGTHS[0]]):
        assert tensor_equal(x.activity,y.activity) and tensor_equal(x.zonal_eligibility,y.zonal_eligibility)
    # Contrasting event must change actual dynamics and is handled natively.
    assert not tensor_equal(a.frames[LENGTHS[0]].activity,b.frames[LENGTHS[0]].activity)
    assert all(e["native_calls"]>=1 for e in a.epoch_receipts+b.epoch_receipts)

    # Real timing, not the score above. Same endpoint-only trace fidelity,
    # same clone/seal, rotating order, 5 repeats, no analytic or capture.
    timings=[]
    for profile in PROFILES:
        initial=owner(43,128);schedule=inputs(43,128,profile)
        times={mode:[] for mode in MODES}
        for rep in range(5):
            ordered=MODES[rep%len(MODES):]+MODES[:rep%len(MODES)]
            result={}
            for mode in ordered:
                t=time.perf_counter(); result[mode]=run(initial,schedule,mode)
                times[mode].append(time.perf_counter()-t)
            for mode in MODES[1:]:owner_parity(result["full"].owner,result[mode].owner)
        med={mode:float(np.median(times[mode])) for mode in MODES}
        timings.append(dict(profile=profile,seconds=med,
                            speedup_vs_full={mode:med["full"]/med[mode] for mode in MODES[1:]},
                            metabolic_vs_always=med["always"]/med["metabolic"],
                            reserved_vs_always=med["always"]/med["reserved"],
                            reserved_vs_periodic=med["periodic"]/med["reserved"],
                            witness_checks={mode:result[mode].witness_checks for mode in MODES},
                            trace_only={mode:result[mode].trace_only_ticks for mode in MODES}))
    return dict(summary=summarize(rows),profiles={p:summarize([r for r in rows if r["profile"]==p])
                                                for p in PROFILES},
                cases=rows,parity_cases=len(rows),logical_ticks=sum(LENGTHS)*len(rows),
                timing=timings,chemistry_controls=dict(ach_low=ach_low,ach_high=ach_high,
                                                       atp_high=atp_high,atp_low=atp_low),
                reserved_chemistry_controls=reserved_controls,
                guards=dict(wave35_optional_allow=value_receipt.allow,wave37_trace_only=m.trace_only_ticks,
                            hard_budget_checks=budget.witness_checks,cost_veto_checks=expensive.witness_checks,
                            future_boundary_invariant=True))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference-only",action="store_true")
    args=parser.parse_args()
    report={"scope":"isolated exact CPU replay; scheduler is compute policy, not ATP energy model",
            "pure":pure(),"policy":MET.__dict__,"reserved_policy":RES.__dict__}
    if not args.reference_only:report["native"]=native()
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":main()
