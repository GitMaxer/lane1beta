"""Wave41 predeclared selected-only witness-search economics.

Fair comparison: every one-seal mode has the same sealed owner/input
contract. Old split Always is a separate engineering comparator, not
evidence of predictive benefit. No live organism or physical energy claim.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns

from predictive_metabolic import PredictivePolicy, Predictor, zone_profile

ROOT=Path(__file__).resolve().parents[2]
POLICY=PredictivePolicy()


def injected():
    p=Predictor(POLICY)
    contexts=[zone_profile(32,3,64,.92,1.,c,g,(.6,.4))
              for c,g in (((32,0),(.9,.2)),((0,0),(.9,.2)),((32,32),(.9,.9)))]
    # True onset is supplied ONLY to the synthetic execution engine, never
    # to the predictor until an actual selected eligible witness sees it.
    phases=[("late",(25,)*6,contexts[0]),("abrupt_early",(0,)*7,contexts[0]),
            ("no_eligible_witness",(None,)*14,contexts[1]),("early",(0,)*12,contexts[2])]
    rows=[]
    for label,onsets,ctx in phases:
        selected=always=checks=baseline_checks=0
        reasons=Counter()
        for true_onset in onsets:
            plan=p.choose(ctx if p.needs_profile() else None,64)
            def execute(first):
                found=(None if first is None or true_onset is None
                       else max(first,true_onset))
                if found is not None and found>61:
                    found=None
                probes=0 if first is None else 62-first if found is None else found-first+1
                native=64 if found is None else found+1
                return found,probes,native*1000+(64-native)*100+probes*120
            found,n,cost=execute(plan.first_probe)
            _,base_n,base_cost=execute(0)
            elapsed=cost+100 if plan.profile is not None else cost
            p.observe(plan,found,n,elapsed)
            selected+=elapsed
            always+=base_cost
            checks+=n
            baseline_checks+=base_n
            reasons[plan.reason]+=1
        rows.append(dict(phase=label,selected_cost=selected,always_cost=always,
                         witness_checks=checks,always_checks=baseline_checks,reasons=dict(reasons)))
    assert any(e["reason"]=="left_censored_veto" for e in p.events)
    assert any(e["reason"]=="lease_admitted" and e["kind"]=="delay" for e in p.events)
    assert any(e["reason"]=="lease_admitted" and e["kind"]=="sleep" for e in p.events)
    assert sum(r["reasons"].get("idle_always",0) for r in rows)>0
    return dict(scope="injected cost model, not native timing",phases=rows,events=p.events,
                totals={k:sum(r[k] for r in rows) for k in ("selected_cost","always_cost",
                                                           "witness_checks","always_checks")})


def native():
    sys.path.insert(0,str(ROOT))
    import numpy as np
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    from dual_time import Epoch
    from native_dual_time import HeldInput,replay
    from native_arbitration import run_schedule
    from metabolic_scheduler import ComputePolicy

    torch.set_num_threads(1)
    modes=("full","always","periodic","reserved","predictive","split_always")
    policies={"periodic":ComputePolicy(mode="periodic"),
              "reserved":ComputePolicy(mode="metabolic_reserved")}

    def fixture(seed,n,variant):
        rng=np.random.default_rng(seed)
        o=CorticalSynapticMesh(2,n,seed=seed,connections_per_source=3)
        o.population_state=torch.tensor(rng.uniform(0,2,(1,n)),dtype=torch.float32)
        o.eligibility.copy_(torch.tensor(rng.uniform(0,8,o.eligibility.shape),dtype=torch.float32))
        o.recurrent_eligibility.copy_(torch.tensor(rng.uniform(0,8,o.recurrent_eligibility.shape),dtype=torch.float32))
        if variant==0:
            profiles=["dense","quiet","quiet","mixed"]*9
        else:
            profiles=["dense","mixed","asym_a","asym_b","quiet","mixed"]*6
            rng.shuffle(profiles)
        schedule=[]
        for i,k in enumerate(profiles):
            weights=[.6,.4]
            if k=="dense":
                spikes=rng.uniform(.8,1,(2,1,n))
                chemistry,ach,release=[[1.,0.,0.],[.9,.05,0.]],.5,2.
            elif k=="quiet":
                spikes=np.zeros((2,1,n))
                chemistry,ach,release=[[.85,.05,0.],[.9,0.,0.]],2.,1.
            elif k=="mixed":
                spikes=np.zeros(2*n)
                idx=rng.choice(2*n,size=max(1,int(.15*2*n)),replace=False)
                spikes[idx]=rng.uniform(.1,1,len(idx))
                spikes=spikes.reshape(2,1,n)
                chemistry,ach,release=[[.4,.15,0.],[.5,.2,0.]],2.,1.
            else:
                spikes=np.zeros((2,1,n))
                spikes[0 if k=="asym_a" else 1]=rng.uniform(.4,.6,(1,n))
                chemistry=([[.9,0.,0.],[.4,.2,0.]] if k=="asym_a"
                           else [[.4,.2,0.],[.9,0.,0.]])
                ach,release=2.,1.
            schedule.append(HeldInput(Epoch(i*64,(i+1)*64),torch.tensor(spikes,dtype=torch.float32),
                                      torch.tensor(weights),torch.tensor(chemistry),ach,release))
        return o,schedule

    def equal(x,y):
        return torch.equal(x.view(torch.int32),y.view(torch.int32)) if x.dtype==torch.float32 else torch.equal(x,y)

    def owner_parity(a,b):
        for name in ("population_state","eligibility","recurrent_eligibility","zone_targets",
                     "zone_connection_weights","recurrent_targets","recurrent_connection_weights"):
            assert equal(getattr(a,name),getattr(b,name)),name
        for name in ("last_tick_id","total_steps","total_updates","last_update_norm","last_telemetry"):
            assert getattr(a,name)==getattr(b,name),name

    def frame_parity(a,b):
        assert len(a.frames)==len(b.frames)
        for x,y in zip(a.frames,b.frames):
            for name in ("activity","winner_zone","final_source","local_chemical_gain",
                         "ne_surprise_gain_by_zone","zonal_eligibility","recurrent_eligibility"):
                assert equal(getattr(x,name),getattr(y,name)),(x.tick_id,name)
            for name in ("tick_id","global_release_gain","recurrent_retention","telemetry"):
                assert getattr(x,name)==getattr(y,name),(x.tick_id,name)
        owner_parity(a.owner,b.owner)

    def execute(o,s,mode):
        if mode=="split_always":
            return run_schedule(o,s,mode="always")
        return replay(o,s,enabled=mode!="full",policy=policies.get(mode),
                      predictive=POLICY if mode=="predictive" else None)

    workloads=[]
    for wi,(n,seed,variant) in enumerate(((32,601,0),(32,607,1),(128,613,0),(128,617,1))):
        o,s=fixture(seed,n,variant)
        untouched,_=fixture(seed,n,variant)
        times={m:[] for m in modes}
        reps=[]
        for rep in range(3):
            offset=(2*rep+wi)%len(modes)
            order=modes[offset:]+modes[:offset]
            result={}
            for m in order:
                start=perf_counter_ns()
                result[m]=execute(o,s,m)
                times[m].append((perf_counter_ns()-start)/1e9)
            for m in modes:
                owner_parity(result["full"].owner,result[m].owner)
            owner_parity(o,untouched)
            p=result["predictive"]
            assert p.native_calls+p.trace_only_ticks==sum(h.epoch.ticks for h in s)
            assert p.prediction.trials<=POLICY.max_trials
            assert all(c.attempts<=POLICY.per_profile_trials for c in p.prediction.cells.values())
            assert all(r["first_probe"] is not None or r["native_calls"]==r["end"]-r["start"]
                       for r in p.epoch_receipts)
            assert all(r["profile"] is None for r in p.epoch_receipts
                       if r["prediction_reason"] in ("idle_always","budget_always"))
            frame_ticks=0
            if rep==0:
                full=replay(o,s,capture=True)
                choices=tuple(r["first_probe"] for r in p.epoch_receipts)
                actual=replay(o,s,enabled=True,capture=True,recorded_probes=choices)
                frame_parity(full,actual)
                owner_parity(p.owner,actual.owner)
                frame_ticks=len(full.frames)
            reps.append(dict(rep=rep,frame_parity_ticks=frame_ticks,
                             modes={m:dict(native_calls=x.native_calls,trace_only_ticks=x.trace_only_ticks,
                                           witness_checks=x.witness_checks) for m,x in result.items()},
                             trials=p.prediction.trials,
                             reasons=dict(Counter(r["prediction_reason"] for r in p.epoch_receipts)),
                             events=p.prediction.events,
                             profile_ns=sum(r["profile_ns"] for r in p.epoch_receipts),
                             observe_ns=sum(r["observe_ns"] for r in p.epoch_receipts),
                             receipts=p.epoch_receipts))
        med={m:statistics.median(times[m]) for m in modes}
        workloads.append(dict(width=n,seed=seed,variant=variant,raw_seconds=times,median_seconds=med,
                              frame_parity_ticks=sum(r["frame_parity_ticks"] for r in reps),
                              endpoint_parity_runs=3,reps=reps))

    # Constructed native control, not prevalence on trained graphs.
    # Identity recurrent contacts guarantee a delayed approach from a high
    # state to a lower held zonal drive. Low immediately after low presents
    # the SAME current profile but an earlier true fixed state.
    def controlled_fixture(kinds):
        n=16
        o=CorticalSynapticMesh(2,n,seed=631,connections_per_source=1)
        o.zone_targets=torch.arange(n,dtype=torch.long).view(1,n,1).expand(2,n,1).clone()
        o.recurrent_targets=torch.arange(n,dtype=torch.long).view(n,1).clone()
        o.eligibility.fill_(2.)
        o.recurrent_eligibility.fill_(3.)
        schedule=[]
        start=0
        for k in kinds:
            high=k=="high"
            ticks=32 if k=="quiet" else 64
            spikes=torch.zeros(2,1,n)
            if k!="quiet":
                spikes[0].fill_(1.)
            schedule.append(HeldInput(Epoch(start,start+ticks),spikes,torch.tensor([1.,0.]),
                                      torch.tensor([[1.,0.,0.],[1.,0.,0.]]),
                                      .5 if high else 2.,1.5 if high else .1 if k=="low" else 1.))
            start+=ticks
        return o,schedule

    controls={}
    for label,kinds in (("earlier_onset",["high","low"]*3+["low"]),
                        ("censored_sleep",["high","quiet"]*4)):
        o,s=controlled_fixture(kinds)
        p=replay(o,s,enabled=True,predictive=POLICY)
        truth=replay(o,s,capture=True)
        reference=replay(o,s,enabled=True)
        recorded=replay(o,s,enabled=True,capture=True,
                        recorded_probes=tuple(r["first_probe"] for r in p.epoch_receipts))
        frame_parity(truth,recorded)
        owner_parity(p.owner,truth.owner)
        assert o.total_steps==0
        reasons=[r["prediction_reason"] for r in p.epoch_receipts]
        if label=="earlier_onset":
            assert reasons[-1]=="trial_delay",reasons
            assert any(e["reason"]=="left_censored_veto" for e in p.prediction.events)
            assert reference.epoch_receipts[-1]["admitted_at"]==s[-1].epoch.start
            assert p.epoch_receipts[-1]["admitted_at"]>s[-1].epoch.start
        else:
            assert reasons[-1]=="trial_sleep",reasons
            assert p.epoch_receipts[-1]["native_calls"]==s[-1].epoch.ticks
            assert p.epoch_receipts[-1]["witness_checks"]==0
        controls[label]=dict(reasons=reasons,events=p.prediction.events,
                             reference_onsets=[None if r["admitted_at"] is None else r["admitted_at"]-r["start"]
                                               for r in reference.epoch_receipts],
                             actual_onsets=[None if r["admitted_at"] is None else r["admitted_at"]-r["start"]
                                            for r in p.epoch_receipts],
                             first_probes=[r["first_probe"] for r in p.epoch_receipts],
                             exact_frame_ticks=len(truth.frames),exact_terminal_parity=True)
    total={m:sum(w["median_seconds"][m] for w in workloads) for m in modes}
    return dict(scope="isolated CPU native exact replay; selected timing, not physical energy",
                policy=POLICY.__dict__,workloads=workloads,aggregate_seconds=total,
                best_one_seal_static=min(("full","always","periodic","reserved"),key=lambda m:total[m]),
                frame_parity_ticks=sum(w["frame_parity_ticks"] for w in workloads),
                endpoint_parity_runs=sum(w["endpoint_parity_runs"] for w in workloads),
                controls=controls)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference-only",action="store_true")
    args=parser.parse_args()
    report=dict(injected=injected())
    if not args.reference_only:
        report["native"]=native()
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
