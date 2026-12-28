"""Bounded native actual-event replay reservoir matched against recency/uniform/full."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase9 import (_build_forks,curriculum,_wave,_same_exposure,POLICIES,MODULES,
    inventory,evaluate,retention_delta)
from tools.probes.cam_native_phase36 import mistake_wave
from ziwago.research.cam_yoked_training import yoked_training_trial,training_manifest
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_mistake_projector import MistakePolicy,mistake_projector_trial
from ziwago.research.cam_projector_replay import ReplayPolicy,EventRetentionPolicy,event_replay_capture_trial,apply_projector_replay
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def capture_wave(core,make,indices,anchor,source,plan,retention):
    pairs=make();manifest=training_manifest(pairs,MODULES,1,"native")
    positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1));start=int(core.chemistry.tick)
    with yoked_training_trial(core,mode="active",positions=positions,training_sha256=manifest,anchor_sha256=anchor,
        source_sha256=source,disposable=True,plan=plan) as physical, training_transport_trial(core,policy=POLICIES["native"],train_pairs=pairs,
        training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries, fork_training_trial(core,
        policy=ForkCreditPolicy(.5,.15,.5,True),train_pairs=pairs,fork_indices=indices,training_sha256=manifest,anchor_sha256=anchor,
        source_sha256=source,disposable=True) as credit, mistake_projector_trial(core,policy=MistakePolicy("observe"),
        train_pairs=pairs,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as gate, event_replay_capture_trial(
        core,training_sha256=manifest,source_sha256=source,retention=retention,disposable=True) as capture:
        result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES)
    return dict(manifest=manifest,physical_ticks=int(core.chemistry.tick)-start,updates=result["spiking_token_updates"],
                query_receipts=queries,physical_receipts=physical,credit_receipts=credit,gate=gate,capture=capture)


def normalized_state_sha(state):
    """Exclude treatment bank and only noncausal wall-clock/cache identities."""
    state["spiking_language_loop"].pop("cam_event_replay_bank",None)
    for row in state["core"].get("language_memory_records",()):
        row.pop("observed_at",None)
    cache=state["core"].get("_apical_episode_cache")
    if isinstance(cache,dict):cache.pop("memory_stamp",None)
    return data_sha256(state)


def run(seed,budget=16):
    core,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory()
    source=runtime_source_sha256();initial=core.export_runtime_state();init=data_sha256(initial);clock=int(core.chemistry.tick)
    def restore(state,digest):
        core.load_runtime_state(state,remove_missing_attributes=True)
        if _identity(core)!=digest:raise RuntimeError("Exact reservoir experiment anchor restore failed")
    def normalized():
        return normalized_state_sha(core.export_runtime_state())
    try:
        make,indices=curriculum(core,old,2,"cam_phase44_matched_old_wave")
        pilot,plan=_wave(core,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(initial,init)
        newmake,newindices=curriculum(core,wave,2,"cam_phase44_counterbalanced_train_repeated")
        groups={"old":old,"new_train_probe":new_probe,"fresh":fresh}
        reference_old=reference_new=None;newpilot=newplan=None;control=None;result={}
        for arm in ("full","delta","uniform","recent"):
            restore(initial,init)
            retention=EventRetentionPolicy("all" if arm=="full" else arm,128 if arm=="full" else budget,seed)
            pre=capture_wave(core,make,indices,init,source,plan,retention);_same_exposure(pilot,pre)
            state=core.export_runtime_state();old_sha=data_sha256(state);norm=normalized()
            bank=core.spiking_language_loop.cam_event_replay_bank;bank_sha=data_sha256(bank)
            raw=[dict(**{k:v for k,v in x.items() if k!="feature"},feature=x["feature"].tolist()) for x in bank]
            from ziwago.research.cam_packed_episode import _tree_shallow_bytes
            accounted=_tree_shallow_bytes(bank)+sum({x["feature"].untyped_storage().data_ptr():x["feature"].untyped_storage().nbytes() for x in bank}.values())
            if reference_old is None:
                reference_old=norm;old_baseline=evaluate(core,{"old":old},("native",))
                newpilot,newplan=_wave(core,newmake,newindices,2,old_sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
                restore(state,old_sha)
            elif norm!=reference_old:raise RuntimeError("Native old training differs beyond exact retention owner")
            new=mistake_wave(core,newmake,newindices,2,old_sha,source,newplan,MistakePolicy("observe"))
            _same_exposure(newpilot,new)
            if data_sha256(core.spiking_language_loop.cam_event_replay_bank)!=bank_sha:raise RuntimeError("Native retained bank changed")
            post=_identity(core);norm=normalized()
            if reference_new is None:
                reference_new=norm;control=evaluate(core,groups,("native",))
            elif norm!=reference_new:raise RuntimeError("Native new training differs beyond exact retention owner")
            replay=apply_projector_replay(core,policy=ReplayPolicy("error",budget=budget,seed=seed),
                expected_bank_sha256=bank_sha,anchor_sha256=post,source_sha256=source,disposable=True)
            evaluated=evaluate(core,groups,("native",))
            retention_result=retention_delta(old_baseline["results"]["native"]["old"],evaluated["results"]["native"]["old"])
            result[arm]=dict(old_training=pre,new_training=new,novel_pilot=newpilot,bank_sha256=bank_sha,historical_bank=raw,
                             normalized_old=reference_old,normalized_new=reference_new,accounted_owner_bytes=accounted,replay=replay,
                             evaluation=evaluated,retention=retention_result)
            print(seed,arm,len(raw),replay["end"],retention_result["free_before"],retention_result["free_after"],
                [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
            del bank,state
        return dict(seed=seed,source_sha256=source,old_pilot=pilot,ordinary_no_replay=control,
                    old_baseline=old_baseline,budget=budget,arms=result,initial_restored=True,
                    normalized_exclusions=["cam_event_replay_bank","language_memory_records.observed_at","_apical_episode_cache.memory_stamp"])
    finally:restore(initial,init)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[73,79,83])
    p.add_argument("--budget",type=int,default=16);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or not 1<=a.budget<=32:
        p.error("Unused output, unique bounded seeds and budget")
    rows=[run(s,a.budget) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_BOUNDED_EVENT_RETENTION_DIAGNOSTIC_NOT_ACCEPTED",
         fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
