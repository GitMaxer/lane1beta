"""Actual native eventful SLL mistake-memory gate on repeated matched exposures."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
from tools.probes.cam_native_phase9 import (_build_forks,curriculum,_wave,_same_exposure,POLICIES,MODULES,
    inventory,evaluate,retention_delta)
from ziwago.research.cam_yoked_training import yoked_training_trial,training_manifest
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_mistake_projector import MistakePolicy,mistake_projector_trial
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


def mistake_wave(core,make,indices,wave_idx,anchor,source,plan,policy,sham_skip=None):
    pairs=make();manifest=training_manifest(pairs,MODULES,wave_idx,"native")
    positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1));start=int(core.chemistry.tick)
    with yoked_training_trial(core,mode="active",positions=positions,training_sha256=manifest,anchor_sha256=anchor,
        source_sha256=source,disposable=True,plan=plan) as physical, training_transport_trial(core,policy=POLICIES["native"],train_pairs=pairs,
        training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries, fork_training_trial(core,
        policy=ForkCreditPolicy(.5,.15,.5,True),train_pairs=pairs,fork_indices=indices,training_sha256=manifest,anchor_sha256=anchor,
        source_sha256=source,disposable=True) as credit, mistake_projector_trial(core,policy=policy,train_pairs=pairs,
        training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True,sham_skip=sham_skip) as gate:
        result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave_idx,training_modules=MODULES)
    return dict(manifest=manifest,physical_ticks=int(core.chemistry.tick)-start,updates=result["spiking_token_updates"],
                query_receipts=queries,physical_receipts=physical,credit_receipts=credit,gate=gate)


def sham_from_training(rows,seed,eos):
    rng=random.Random(seed+997);skip=set()
    for stop in (False,True):
        group=[r for r in rows if (r["target"]==eos)==stop]
        n=sum(not r["memorized_update"] for r in group)
        positions=[(r["pair_index"],r["position"]) for r in group]
        rng.shuffle(positions);skip.update(positions[:n])
    return frozenset(skip)


def run(seed,arms=("mistake_only","memorized","yoked_sham")):
    core,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory()
    source=runtime_source_sha256();initial=core.export_runtime_state();init=data_sha256(initial);clock=int(core.chemistry.tick)
    def restore(state,digest,tick):
        core.load_runtime_state(state,remove_missing_attributes=True)
        if _identity(core)!=digest or data_sha256(state)!=digest or int(core.chemistry.tick)!=tick:
            raise RuntimeError("Exact native mistake anchor restore failed")
    try:
        make,indices=curriculum(core,old,2,"cam_phase6_train_synthetic")
        pilot,plan=_wave(core,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(initial,init,clock)
        pre=mistake_wave(core,make,indices,1,init,source,plan,MistakePolicy("observe"))
        _same_exposure(pilot,pre)
        state=core.export_runtime_state();old_sha=data_sha256(state);old_clock=int(core.chemistry.tick)
        baseline=evaluate(core,{"old":old},("native",))
        if _identity(core)!=old_sha:raise RuntimeError("Old native anchor changed")
        # Independent cues repeat in a second matched actual presentation;
        # historical mistake trace is meaningful only on repeated contexts.
        make,indices=curriculum(core,wave,2,"cam_phase36_counterbalanced_train_repeated")
        pilot,plan=_wave(core,make,indices,2,old_sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,old_sha,old_clock)
        result={};sham=None
        for arm in ("observe",*arms):
            trained=mistake_wave(core,make,indices,2,old_sha,source,plan,MistakePolicy(arm),sham if arm=="yoked_sham" else None)
            _same_exposure(pilot,trained)
            if arm=="observe":sham=sham_from_training(trained["gate"]["rows"],seed,core.eos_token_id)
            evaluated=evaluate(core,{"old":old,"new_train_probe":new_probe,"fresh":fresh},("native",))
            retention=retention_delta(baseline["results"]["native"]["old"],evaluated["results"]["native"]["old"])
            result[arm]=dict(training=trained,evaluation=evaluated,retention=retention)
            restore(state,old_sha,old_clock)
            print(seed,arm,trained["updates"],trained["gate"]["skipped"],retention["free_before"],retention["free_after"],retention["mean_margin_delta"],
                [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
        return dict(seed=seed,source_sha256=source,initial_restored=True,old_training=pre,old_baseline=baseline,
                    novel_pilot=pilot,sham_plan=sorted(sham),arms=result)
    finally:restore(initial,init,clock)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53])
    p.add_argument("--arms",choices=["mistake_only","memorized","yoked_sham"],nargs="+",default=["mistake_only","memorized","yoked_sham"])
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or len(a.arms)!=len(set(a.arms)):
        p.error("Unused output, unique bounded seeds/arms")
    rows=[run(s,tuple(a.arms)) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_LOCAL_MISTAKE_PROJECTOR_DIAGNOSTIC_NOT_ACCEPTED",
         fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
