"""Actual native event-bound projector fast/slow metaplasticity, matched curriculum."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase9 import (_build_forks,curriculum,_wave,_same_exposure,POLICIES,MODULES,
    inventory,evaluate,retention_delta)
from ziwago.research.cam_yoked_training import yoked_training_trial,training_manifest
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_meta_projector import MetaPolicy,meta_projector_trial
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


def meta_wave(core,make,indices,wave_idx,anchor,source,plan,policy):
    pairs=make();manifest=training_manifest(pairs,MODULES,wave_idx,"native")
    positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1));start=int(core.chemistry.tick)
    with yoked_training_trial(core,mode="active",positions=positions,training_sha256=manifest,anchor_sha256=anchor,
        source_sha256=source,disposable=True,plan=plan) as physical, training_transport_trial(core,policy=POLICIES["native"],train_pairs=pairs,
        training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries, fork_training_trial(core,
        policy=ForkCreditPolicy(.5,.15,.5,True),train_pairs=pairs,fork_indices=indices,training_sha256=manifest,anchor_sha256=anchor,
        source_sha256=source,disposable=True) as credit, meta_projector_trial(core,policy=policy,train_pairs=pairs,
        training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as meta:
        result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave_idx,training_modules=MODULES)
    return dict(manifest=manifest,physical_ticks=int(core.chemistry.tick)-start,updates=result["spiking_token_updates"],
                query_receipts=queries,physical_receipts=physical,credit_receipts=credit,meta=meta)


def run(seed,arms=("observe","factorized","uniform","column")):
    core,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory()
    source=runtime_source_sha256();initial=core.export_runtime_state();init=data_sha256(initial);clock=int(core.chemistry.tick)
    def restore(state,digest,tick):
        core.load_runtime_state(state,remove_missing_attributes=True)
        if _identity(core)!=digest or data_sha256(state)!=digest or int(core.chemistry.tick)!=tick:
            raise RuntimeError("Exact native meta anchor restore failed")
    try:
        make,indices=curriculum(core,old,2,"cam_phase6_train_synthetic")
        pilot,plan=_wave(core,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(initial,init,clock)
        control,_=_wave(core,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan)
        _same_exposure(pilot,control)
        def normalized_control(snapshot):
            # Different actual replay times and process-local runtime cache
            # identity stamps are bookkeeping, not neural content.
            snapshot["core"].get("_apical_episode_cache",{}).pop("memory_stamp",None)
            for record in snapshot["core"].get("language_memory_records",[]):
                record.pop("observed_at",None)
            return data_sha256(snapshot)
        control_sha=normalized_control(core.export_runtime_state())
        restore(initial,init,clock)
        pre=meta_wave(core,make,indices,1,init,source,plan,MetaPolicy("observe"))
        _same_exposure(pilot,pre)
        state=core.export_runtime_state();old_sha=data_sha256(state);old_clock=int(core.chemistry.tick)
        stripped=core.export_runtime_state();stripped["spiking_language_loop"].pop("cam_meta_projector")
        if normalized_control(stripped)!=control_sha:raise RuntimeError("Observe-only meta history changed native old neural content")
        baseline=evaluate(core,{"old":old},("native",))
        if _identity(core)!=old_sha:raise RuntimeError("Common old anchor changed")
        make,indices=curriculum(core,wave,1,"cam_phase34_counterbalanced_train")
        pilot,plan=_wave(core,make,indices,2,old_sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,old_sha,old_clock)
        result={}
        for arm in arms:
            trained=meta_wave(core,make,indices,2,old_sha,source,plan,MetaPolicy(arm))
            _same_exposure(pilot,trained)
            evaluated=evaluate(core,{"old":old,"new_train_probe":new_probe,"fresh":fresh},("native",))
            retention=retention_delta(baseline["results"]["native"]["old"],evaluated["results"]["native"]["old"])
            result[arm]=dict(training=trained,evaluation=evaluated,retention=retention)
            restore(state,old_sha,old_clock)
            print(seed,arm,trained["updates"],retention["free_before"],retention["free_after"],retention["mean_margin_delta"],
                [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
        return dict(seed=seed,source_sha256=source,initial_restored=True,old_training=pre,old_baseline=baseline,
                    old_native_exact_normalized_control=True,old_native_normalized_sha256=control_sha,
                    normalized_out=("core._apical_episode_cache.memory_stamp","core.language_memory_records[].observed_at","spiking_language_loop.cam_meta_projector"),novel_pilot=pilot,arms=result)
    finally:restore(initial,init,clock)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53])
    p.add_argument("--arms",choices=["observe","factorized","uniform","column"],nargs="+",default=["observe","factorized","uniform","column"])
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or len(a.arms)!=len(set(a.arms)):
        p.error("Unused output, unique bounded seeds/arms")
    rows=[run(s,tuple(a.arms)) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_LOCAL_META_PROJECTOR_DIAGNOSTIC_NOT_ACCEPTED",
         fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
