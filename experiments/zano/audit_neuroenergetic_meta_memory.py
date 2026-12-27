"""Wave39: measured calibration -> two unseen wired owners, guarded transfer."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import tempfile
from time import perf_counter_ns
from neuroenergetic_arbitration import Arbiter,Config,MODES,context_of
from neuroenergetic_meta_memory import Domain,MemoryPolicy,export_memory,load_memory

ROOT=Path(__file__).resolve().parents[2]
POLICY=MemoryPolicy()
CONFIG=Config()


def pure():
    rng=random.Random(39)
    domains=Domain("simulation-v1","injected","abstract","1","selected")
    c=[context_of(32,2,3,64,d,r,g) for d,r,g in ((.8,.7,1.),(.0,.92,.8),(.15,.92,.3))]
    table=[dict(full=1000,always=550,periodic=650,reserved=700),
           dict(full=500,always=900,periodic=800,reserved=700),
           dict(full=1000,always=850,periodic=750,reserved=600)]
    a=Arbiter(CONFIG);now=10**12
    for i in range(45):
        j=i%3;d=a.choose(c[j],64);a.observe(d,table[j][d.mode]*64)
    data=export_memory(a,domains,"synthetic-source",now_ns=now)
    rows=[]
    for stage in range(2):
        cold=Arbiter(CONFIG)
        imported=load_memory(data,domains,CONFIG,POLICY,now_ns=now+stage*1000+1)
        warm=imported.controller
        total={"cold":0,"warm":0}
        # In second target the quiet context's actual full cost changes
        # substantially, demonstrating fail-cold on live anchor mismatch.
        target=[dict(t) for t in table]
        if stage==1:target[1]=dict(full=1400,always=650,periodic=800,reserved=900)
        for i in range(36):
            j=i%3;scale=rng.uniform(.99,1.01)
            cost={m:round(v*64*scale) for m,v in target[j].items()}
            for label,arb in (("cold",cold),("warm",warm)):
                d=arb.choose(c[j],64);arb.observe(d,cost[d.mode]);total[label]+=cost[d.mode]
        rows.append(dict(stage=stage,loaded=imported.contexts,cost=total,
                         cold_exploration=cold.exploration,warm_lifetime_exploration=warm.exploration,warm_lifetime_validations=warm.validations,
                         memory_events=[e["reason"] for e in warm.events],
                         warm_modes=dict(Counter(e["mode"] for e in warm.history))))
        data=export_memory(warm,domains,f"synthetic-target-{stage}",now_ns=now+(stage+1)*1000)
    assert "anchor_mismatch" in rows[1]["memory_events"]
    return dict(scope="injected costs, not native timing",targets=rows)


def native():
    sys.path.insert(0,str(ROOT))
    import numpy as np
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    from dual_time import Epoch
    from native_dual_time import HeldInput
    from native_arbitration import run_schedule
    from native_meta_memory import current_domain,graph_digest
    torch.set_num_threads(1)
    domain=current_domain()

    def fixture(seed,n,count,pattern):
        rng=np.random.default_rng(seed)
        initial=CorticalSynapticMesh(2,n,seed=seed,connections_per_source=3)
        initial.population_state=torch.tensor(rng.uniform(0,2,(1,n)),dtype=torch.float32)
        initial.eligibility.copy_(torch.tensor(rng.uniform(0,8,initial.eligibility.shape),dtype=torch.float32))
        initial.recurrent_eligibility.copy_(torch.tensor(rng.uniform(0,8,initial.recurrent_eligibility.shape),
                                                        dtype=torch.float32))
        profiles=["dense","mixed","quiet"]*(count//3)
        if pattern=="blocks":profiles=(["dense"]*4+["mixed"]*4+["quiet"]*4)*(count//12)
        elif pattern=="shuffle":rng.shuffle(profiles)
        schedule=[]
        for i,p in enumerate(profiles):
            if p=="dense":
                spikes=rng.uniform(.8,1,(2,1,n));chem=[[1.,0.,0.],[.9,.05,0.]];ach=.5;release=2.
            elif p=="mixed":
                spikes=np.zeros(2*n);idx=rng.choice(2*n,size=max(1,int(.15*2*n)),replace=False)
                spikes[idx]=rng.uniform(.1,1,len(idx));spikes=spikes.reshape(2,1,n)
                chem=[[.4,.15,0.],[.5,.2,0.]];ach=2.;release=1.
            else:
                spikes=np.zeros((2,1,n));chem=[[.85,.05,0.],[.9,0.,0.]];ach=2.;release=1.
            schedule.append(HeldInput(Epoch(i*64,(i+1)*64),torch.tensor(spikes,dtype=torch.float32),
                                      torch.tensor([.55,.45]),torch.tensor(chem),ach,release))
        return initial,schedule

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
    with tempfile.TemporaryDirectory(prefix="zano-memory-") as directory:
        for n,source_seed,target_seeds in ((32,463,(479,491)),(128,467,(499,503))):
            source,schedule=fixture(source_seed,n,45,"alternate")
            source_untouched,_=fixture(source_seed,n,45,"alternate")
            calibration=run_schedule(source,schedule,mode="adaptive")
            owner_parity(source,source_untouched)
            t=perf_counter_ns()
            payload=export_memory(calibration.controller,domain,
                                  f"calibration-{source_seed}-{graph_digest(source)}")
            path=Path(directory)/f"memory-{n}.json";path.write_bytes(payload)
            export_ns=perf_counter_ns()-t
            calibration_bank=json.loads(payload)
            targets=[];graph_ids=[graph_digest(source)]
            for stage,seed in enumerate(target_seeds):
                initial,schedule=fixture(seed,n,36,"blocks" if stage==0 else "shuffle")
                untouched,_=fixture(seed,n,36,"blocks" if stage==0 else "shuffle")
                graph=graph_digest(initial)
                assert graph not in graph_ids
                graph_ids.append(graph)
                modes=("full","always","cold","warm")
                times={m:[] for m in modes};reps=[]
                onward=None
                for rep in range(3):
                    order=modes[rep:]+modes[:rep];result={};loaded=None
                    for mode in order:
                        start=perf_counter_ns()
                        if mode=="warm":
                            # Include domain fingerprint, file read, checksum,
                            # validation and construction in wall-time.
                            loaded=load_memory(path.read_bytes(),current_domain(),CONFIG,POLICY)
                            out=run_schedule(initial,schedule,mode="adaptive",controller=loaded.controller)
                        else:
                            out=run_schedule(initial,schedule,mode="adaptive" if mode=="cold" else mode)
                        times[mode].append((perf_counter_ns()-start)/1e9)
                        result[mode]=out
                    for m in modes:owner_parity(result["full"].owner,result[m].owner)
                    owner_parity(initial,untouched)
                    warm=result["warm"];cold=result["cold"]
                    assert sum(e["exploratory"] for e in warm.epoch_receipts)==warm.exploration
                    assert warm.controller.exploration<=CONFIG.global_exploration
                    assert warm.controller.validations<=POLICY.max_validations
                    assert all(v<=POLICY.per_context_validations for v in warm.controller.validation_by_context.values())
                    assert len(warm.epoch_receipts)==len(schedule)
                    if rep==0:
                        # Transfer the FIRST actual target run, not the
                        # fastest or an oracle-selected repetition.
                        t=perf_counter_ns()
                        onward=export_memory(warm.controller,domain,f"target-{seed}-{graph}")
                        onward_export_ns=perf_counter_ns()-t
                        full=run_schedule(initial,schedule,mode="full",capture=True)
                        for m in ("cold","warm"):
                            choices=tuple(e["mode"] for e in result[m].epoch_receipts)
                            recorded=run_schedule(initial,schedule,mode="recorded",recorded=choices,capture=True)
                            frame_parity(full,recorded)
                    reps.append(dict(rep=rep,load_reason=loaded.reason,contexts=loaded.contexts,
                                     samples=loaded.samples,cold_exploration=cold.exploration,
                                     warm_exploration=warm.exploration,
                                     lifetime_exploration=warm.controller.exploration,
                                     warm_validations=sum(e["reason"]=="memory_candidate" for e in warm.epoch_receipts),
                                     lifetime_validations=warm.controller.validations,
                                     drift_resets=warm.drift_resets,
                                     cold_modes=dict(Counter(e["mode"] for e in cold.epoch_receipts)),
                                     warm_modes=dict(Counter(e["mode"] for e in warm.epoch_receipts)),
                                     warm_reasons=dict(Counter(e["reason"] for e in warm.epoch_receipts)),
                                     memory_events=warm.controller.events,
                                     cold_native_calls=cold.native_calls,warm_native_calls=warm.native_calls,
                                     cold_trace_ticks=cold.trace_only_ticks,warm_trace_ticks=warm.trace_only_ticks,
                                     cold_decisions=cold.epoch_receipts,warm_decisions=warm.epoch_receipts))
                assert onward is not None
                path.write_bytes(onward)
                med={m:statistics.median(times[m]) for m in modes}
                targets.append(dict(seed=seed,graph=graph,stage=stage,input_bank_sha=hashlib.sha256(payload).hexdigest(),
                                    output_bank=json.loads(onward),output_bank_sha=hashlib.sha256(onward).hexdigest(),
                                    export_ns=onward_export_ns,raw_seconds=times,median_seconds=med,
                                    warm_vs_cold=med["cold"]/med["warm"],warm_vs_always=med["always"]/med["warm"],
                                    warm_vs_full=med["full"]/med["warm"],frame_parity_ticks=36*64,
                                    endpoint_parity_runs=3,reps=reps))
                payload=onward
            total_cold=sum(t["median_seconds"]["cold"] for t in targets)
            total_warm=sum(t["median_seconds"]["warm"]+t["export_ns"]/1e9 for t in targets)
            rows.append(dict(width=n,calibration_seed=source_seed,calibration_graph=graph_ids[0],
                             calibration_seconds=calibration.elapsed_ns/1e9,
                             calibration_export_ns=export_ns,calibration_bank=calibration_bank,
                             calibration_exploration=calibration.exploration,
                             target_cold_seconds=total_cold,target_warm_seconds=total_warm,
                             warmed_savings_seconds=total_cold-total_warm,
                             calibration_plus_target_seconds=calibration.elapsed_ns/1e9+export_ns/1e9+total_warm,
                             targets=targets))
        incompatible=load_memory(payload,replace(domain,threads="deliberate-mismatch"))
        assert incompatible.reason=="domain_mismatch"
        assert not incompatible.controller.cells
    # Native regression of the precise v1 failure: source uses every
    # discovery token, then known incumbent still receives ONE bounded
    # validation on unseen wiring. No fabricated prior measurements.
    def dense_only(schedule):
        rows=[h for h in schedule if h.p_release==2.]
        return [HeldInput(Epoch(i*64,(i+1)*64),h.spikes,h.zone_weights,h.zone_state,h.ach,h.p_release)
                for i,h in enumerate(rows)]
    cfg=replace(CONFIG,global_exploration=6,per_context_exploration=6)
    source,sc=fixture(509,32,45,"alternate")
    calibration=run_schedule(source,dense_only(sc),mode="adaptive",config=cfg)
    assert calibration.controller.exploration==6
    assert any(c.incumbent!="full" for c in calibration.controller.cells.values())
    bank=export_memory(calibration.controller,domain,f"exhausted-native-{graph_digest(source)}")
    imported=load_memory(bank,domain,cfg,POLICY)
    target,ts=fixture(521,32,36,"alternate")
    ts=dense_only(ts)
    actual=run_schedule(target,ts,mode="adaptive",config=cfg,controller=imported.controller)
    baseline=run_schedule(target,ts,mode="full",config=cfg)
    owner_parity(actual.owner,baseline.owner)
    assert actual.controller.exploration==6 and actual.controller.validations==1
    assert any(e["reason"]=="memory_candidate" for e in actual.epoch_receipts)
    return dict(domain=domain.__dict__,workloads=rows,frame_parity_ticks=sum(t["frame_parity_ticks"] for w in rows for t in w["targets"]),
                endpoint_parity_runs=sum(t["endpoint_parity_runs"] for w in rows for t in w["targets"]),
                incompatible_signature_rejected=True,
                exhausted_discovery_control=dict(source_exploration=calibration.controller.exploration,
                                                 target_exploration=actual.controller.exploration,
                                                 target_validations=actual.controller.validations,
                                                 target_memory_events=actual.controller.events,
                                                 exact_terminal_parity=True))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference-only",action="store_true")
    args=parser.parse_args()
    report=dict(scope="selected-only isolated CPU timing metadata, not neural state or actual ATP",pure=pure())
    if not args.reference_only:report["native"]=native()
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":main()
