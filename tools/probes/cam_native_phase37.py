"""Actual native event trace capture and explicit historical projector-only replay."""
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
from ziwago.research.cam_projector_replay import ReplayPolicy,event_replay_capture_trial,apply_projector_replay
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def capture_wave(core,make,indices,anchor,source,plan):
    pairs=make();manifest=training_manifest(pairs,MODULES,1,"native")
    positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1));start=int(core.chemistry.tick)
    with yoked_training_trial(core,mode="active",positions=positions,training_sha256=manifest,anchor_sha256=anchor,
        source_sha256=source,disposable=True,plan=plan) as physical, training_transport_trial(core,policy=POLICIES["native"],train_pairs=pairs,
        training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries, fork_training_trial(core,
        policy=ForkCreditPolicy(.5,.15,.5,True),train_pairs=pairs,fork_indices=indices,training_sha256=manifest,anchor_sha256=anchor,
        source_sha256=source,disposable=True) as credit, mistake_projector_trial(core,policy=MistakePolicy("observe"),
        train_pairs=pairs,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as gate, event_replay_capture_trial(
        core,training_sha256=manifest,source_sha256=source,disposable=True) as capture:
        result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES)
    return dict(manifest=manifest,physical_ticks=int(core.chemistry.tick)-start,updates=result["spiking_token_updates"],
                query_receipts=queries,physical_receipts=physical,credit_receipts=credit,gate=gate,capture=capture)


def run(seed,arms=("uniform","error","balanced_error","recent")):
    core,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory()
    source=runtime_source_sha256();initial=core.export_runtime_state();init=data_sha256(initial);clock=int(core.chemistry.tick)
    def restore(state,digest,tick):
        core.load_runtime_state(state,remove_missing_attributes=True)
        if _identity(core)!=digest or data_sha256(state)!=digest or int(core.chemistry.tick)!=tick:
            raise RuntimeError("Exact native replay anchor restore failed")
    try:
        make,indices=curriculum(core,old,2,"cam_phase6_train_synthetic")
        pilot,plan=_wave(core,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(initial,init,clock)
        pre=capture_wave(core,make,indices,init,source,plan);_same_exposure(pilot,pre)
        state=core.export_runtime_state();old_sha=data_sha256(state);old_clock=int(core.chemistry.tick)
        loop=core.spiking_language_loop
        bank_sha=data_sha256(loop.cam_event_replay_bank)
        bank=[dict(**{k:v for k,v in x.items() if k!="feature"},feature=x["feature"].tolist()) for x in loop.cam_event_replay_bank]
        old_enc=loop.temporal_encoder.detach().clone();old_mesh=loop.mesh_vector_encoder.detach().clone()
        baseline=evaluate(core,{"old":old},("native",))
        if _identity(core)!=old_sha:raise RuntimeError("Common old anchor changed")
        make,indices=curriculum(core,wave,2,"cam_phase37_counterbalanced_train_repeated")
        pilot,plan=_wave(core,make,indices,2,old_sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,old_sha,old_clock)
        new=mistake_wave(core,make,indices,2,old_sha,source,plan,MistakePolicy("observe"))
        _same_exposure(pilot,new)
        assert data_sha256(loop.cam_event_replay_bank)==bank_sha
        post_state=core.export_runtime_state();post=data_sha256(post_state);post_clock=int(core.chemistry.tick)
        encoder_drift=float((loop.temporal_encoder-old_enc).norm());mesh_drift=float((loop.mesh_vector_encoder-old_mesh).norm())
        groups={"old":old,"new_train_probe":new_probe,"fresh":fresh}
        control=evaluate(core,groups,("native",))
        result={}
        for arm in arms:
            replay=apply_projector_replay(core,policy=ReplayPolicy(arm,budget=16,seed=seed),
                expected_bank_sha256=bank_sha,anchor_sha256=post,source_sha256=source,disposable=True)
            evaluated=evaluate(core,groups,("native",))
            retention=retention_delta(baseline["results"]["native"]["old"],evaluated["results"]["native"]["old"])
            result[arm]=dict(replay=replay,evaluation=evaluated,retention=retention)
            restore(post_state,post,post_clock)
            print(seed,arm,replay["start"],replay["end"],retention["free_before"],retention["free_after"],
                [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
        return dict(seed=seed,source_sha256=source,initial_restored=True,old_training=pre,old_baseline=baseline,
                    new_training=new,novel_pilot=pilot,ordinary_no_replay=control,
                    temporal_encoder_drift=encoder_drift,mesh_encoder_drift=mesh_drift,bank_sha256=bank_sha,historical_bank=bank,arms=result)
    finally:restore(initial,init,clock)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53])
    p.add_argument("--arms",choices=["uniform","error","balanced_error","recent"],nargs="+",default=["uniform","error","balanced_error","recent"])
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or len(a.arms)!=len(set(a.arms)):
        p.error("Unused output, unique bounded seeds/arms")
    rows=[run(s,tuple(a.arms)) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_HISTORICAL_READOUT_REPLAY_DIAGNOSTIC_NOT_ACCEPTED",
         fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
