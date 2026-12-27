"""Wave 38: selected-only cost learning, native endpoint timing and parity."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import statistics
import random
from neuroenergetic_arbitration import Arbiter,Config,MODES,context_of

ROOT=Path(__file__).resolve().parents[2]


def pure():
    # Deterministic injected cost regimes, not simulated native latency.
    # Three contexts; cost order reverses in second half. Each step
    # supplies ONLY the cost of the arm actually selected.
    rng=random.Random(38)
    contexts=[context_of(32,2,3,64,d,r,g) for d,r,g in
              ((.9,.7,1.),(.0,.92,.3),(.15,.7,.7))]
    before=[dict(full=1000,always=550,periodic=650,reserved=700),
            dict(full=500,always=900,periodic=800,reserved=700),
            dict(full=1000,always=850,periodic=750,reserved=600)]
    after=[dict(full=700,always=1450,periodic=600,reserved=800),
           dict(full=1100,always=800,periodic=600,reserved=700),
           dict(full=1000,always=550,periodic=850,reserved=1500)]
    a=Arbiter(Config(max_age=128,global_exploration=48,per_context_exploration=12,
                     drift_ratio=1.3,drift_patience=2))
    sums={m:0 for m in MODES+("adaptive","oracle")}
    phase=[]
    for block,table in enumerate((before,after)):
        costs={m:0 for m in sums};counts=Counter()
        for i in range(90):
            j=i%3
            # Same common multiplicative noise across hypothetical arms.
            scale=1+rng.uniform(-.015,.015)
            values={m:round(v*scale*64) for m,v in table[j].items()}
            d=a.choose(contexts[j],64)
            a.observe(d,values[d.mode])
            counts[d.mode]+=1
            for m in MODES:costs[m]+=values[m]
            costs["adaptive"]+=values[d.mode];costs["oracle"]+=min(values.values())
        for m,v in costs.items():sums[m]+=v
        phase.append(dict(phase=block,selected_counts=dict(counts),cost=costs))
    assert a.exploration<=a.config.global_exploration and a.drift_resets>0
    return dict(scope="injected cost experiment, not native timing",decisions=a.serial,
                exploration=a.exploration,drift_resets=a.drift_resets,cost=sums,phase=phase)


def native():
    sys.path.insert(0,str(ROOT))
    import numpy as np
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    from dual_time import Epoch
    from native_dual_time import HeldInput
    from native_arbitration import run_schedule,current_context

    torch.set_num_threads(1)
    modes=MODES+("adaptive",)
    config=Config()
    # Predeclared distinct seeds, contexts and event ordering. Context
    # labels below are audit-only, never passed to the arbiter.
    def fixture(seed,n):
        rng=np.random.default_rng(seed)
        initial=CorticalSynapticMesh(2,n,seed=seed,connections_per_source=3)
        initial.population_state=torch.tensor(rng.uniform(0,2,(1,n)),dtype=torch.float32)
        initial.eligibility.copy_(torch.tensor(rng.uniform(0,8,initial.eligibility.shape),dtype=torch.float32))
        initial.recurrent_eligibility.copy_(torch.tensor(rng.uniform(0,8,initial.recurrent_eligibility.shape),
                                                        dtype=torch.float32))
        profiles=["dense","mixed","quiet"]*20
        # A second stream uses blockwise chemistry changes; the same number
        # of epochs per context, no profile ID passed to the controller.
        if seed==151:
            profiles=(["dense"]*5+["mixed"]*5+["quiet"]*5)*4
        schedule=[]
        for i,p in enumerate(profiles):
            if p=="dense":
                spikes=rng.uniform(.8,1,(2,1,n));chem=[[1.,0.,0.],[.9,.05,0.]];ach=.5;release=2.
            elif p=="mixed":
                spikes=np.zeros(2*n)
                idx=rng.choice(2*n,size=max(1,int(.15*2*n)),replace=False)
                spikes[idx]=rng.uniform(.1,1,len(idx))
                spikes=spikes.reshape(2,1,n);chem=[[.4,.15,0.],[.5,.2,0.]];ach=2.;release=1.
            else:
                spikes=np.zeros((2,1,n));chem=[[.85,.05,0.],[.9,0.,0.]];ach=2.;release=1.
            schedule.append(HeldInput(Epoch(i*64,(i+1)*64),torch.tensor(spikes,dtype=torch.float32),
                                      torch.tensor([.55,.45]),torch.tensor(chem),ach,release))
        return initial,schedule,profiles

    def equal(x,y):
        if x.dtype==torch.float32:return torch.equal(x.view(torch.int32),y.view(torch.int32))
        return torch.equal(x,y)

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

    rows=[]
    for seed,n in ((38,32),(151,128)):
        initial,schedule,profiles=fixture(seed,n)
        untouched,_,_=fixture(seed,n)
        times={m:[] for m in modes};runs=[]
        # Fresh arbiter each repeat. Same epoch cloning in all modes.
        # Alternate position; no counterfactual durations feed the online arm.
        for rep in range(3):
            order=modes[rep:]+modes[:rep]
            result={m:run_schedule(initial,schedule,mode=m,config=config) for m in order}
            for m in modes:
                times[m].append(result[m].elapsed_ns/1e9)
                owner_parity(result["full"].owner,result[m].owner)
            owner_parity(initial,untouched)
            a=result["adaptive"]
            assert a.exploration<=config.global_exploration
            assert len(a.epoch_receipts)==len(schedule)
            assert all(e["native_calls"]>=1 for e in a.epoch_receipts)
            assert sum(e["exploratory"] for e in a.epoch_receipts)==a.exploration
            # Collect actual decisions, only measured chosen cost, and
            # context-wise selections; preserve run truth in artifact.
            runs.append(dict(rep=rep,exploration=a.exploration,drift_resets=a.drift_resets,
                             selector_ns=a.selector_ns,mode_counts=dict(Counter(e["mode"] for e in a.epoch_receipts)),
                             selections_by_profile={p:dict(Counter(e["mode"] for e,label in zip(a.epoch_receipts,profiles) if label==p))
                                                    for p in set(profiles)},
                             decisions=a.epoch_receipts,trace_only_ticks=a.trace_only_ticks,
                             witness_checks=a.witness_checks,native_calls=a.native_calls))
        # Reconstruct each frame from the first actual online decision
        # stream; exact full baseline independently replays same inputs.
        choices=tuple(e["mode"] for e in runs[0]["decisions"])
        full=run_schedule(initial,schedule,mode="full",capture=True)
        chosen=run_schedule(initial,schedule,mode="recorded",recorded=choices,capture=True)
        frame_parity(full,chosen)
        owner_parity(initial,untouched)
        med={m:float(statistics.median(times[m])) for m in modes}
        static=min(MODES,key=lambda m:med[m])
        rows.append(dict(seed=seed,width=n,epochs=len(schedule),logical_ticks=64*len(schedule),
                         median_seconds=med,raw_seconds=times,best_static=static,
                         adaptive_speedup_vs_full=med["full"]/med["adaptive"],
                         adaptive_vs_best_static=med[static]/med["adaptive"],
                         frame_parity_ticks=len(full.frames),endpoint_parity_runs=3,
                         recorded_counts=dict(native=chosen.native_calls,trace_only=chosen.trace_only_ticks,
                                              checks=chosen.witness_checks),
                         adaptive_runs=runs))
    # Chemistry actually changes context at fixed owner, input and wiring;
    # the native measured output fields confirm the feature extraction.
    initial,schedule,_=fixture(38,32)
    h=schedule[0]
    strong=HeldInput(h.epoch,h.spikes,h.zone_weights,torch.tensor([[1.,0.,0.],[1.,0.,0.]]),0.,1.)
    weak=HeldInput(h.epoch,h.spikes,h.zone_weights,torch.tensor([[.15,.35,0.],[.15,.35,0.]]),2.,1.)
    a=current_context(initial,strong);b=current_context(initial,weak)
    assert a.retention_bin!=b.retention_bin and a.gain_bin!=b.gain_bin
    f=run_schedule(initial,[strong],mode="full",capture=True).frames[0]
    g=run_schedule(initial,[weak],mode="full",capture=True).frames[0]
    assert f.recurrent_retention<g.recurrent_retention
    assert float(f.local_chemical_gain.mean())>float(g.local_chemical_gain.mean())
    # Invalid recorded mode must reject before any native replay.
    try:
        run_schedule(initial,[strong],mode="recorded",recorded=("approximate",))
        raise AssertionError("invalid mode admitted")
    except ValueError:pass
    return dict(workloads=rows,frame_parity_ticks=sum(r["frame_parity_ticks"] for r in rows),
                endpoint_parity_runs=sum(r["endpoint_parity_runs"] for r in rows),
                chemistry_control=dict(strong_context=[a.retention_bin,a.gain_bin],
                                       weak_context=[b.retention_bin,b.gain_bin],
                                       actual_retention=[f.recurrent_retention,g.recurrent_retention],
                                       actual_gain=[float(f.local_chemical_gain.mean()),float(g.local_chemical_gain.mean())]),
                invalid_mode_rejected=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference-only",action="store_true")
    args=parser.parse_args()
    report=dict(scope="selected-only measured isolated CPU replay; not live neural energy",
                pure=pure())
    if not args.reference_only:report["native"]=native()
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":main()
