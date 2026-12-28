"""Actual paired native readout observations and drift-compensated historical replay."""
import argparse,json,random
from pathlib import Path
import torch
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate
from tools.probes.cam_native_phase37 import capture_wave
from tools.probes.cam_native_phase36 import mistake_wave
from tools.probes.cam_native_phase8 import _read_row
from ziwago.research.cam_mistake_projector import MistakePolicy
from ziwago.research.cam_drift_alignment import apply_aligned_replay,calibrate_alignment,geometry_error,_paired
from ziwago.research.cam_context_frontier import _prepare,_native_distribution
from ziwago.research.cam_context_transport import context_transport_trial
from ziwago.research.cam_quiet import settle_quiet,QuietPolicy
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def observations(core,anchor,source):
    # No response labels, no old/new training prompt, no task target: distinct
    # lexical permutation stimuli and prespecified non-answer token prefixes.
    spec={
        "fit":[("basal bottom-up neurons","signals apical"),("integrate neurons basal","dendrites signals"),
               ("predictions signals apical","neurons basal"),("top-down basal inhibit","apical integrate"),
               ("neurons apical signals","predictions basal"),("dendrites sensory neurons","inhibit basal"),
               ("integrate apical predictions","basal signals"),("signals integrate dendrites","top-down neurons")],
        "dev":[("basal neurons integrate","apical inhibit"),("signals basal dendrites","neurons integrate"),
               ("predictions apical sensory","basal dendrites"),("apical inhibit neurons","signals basal")],
        "test":[("integrate signals basal","neurons apical"),("neurons basal predictions","dendrites inhibit"),
                ("dendrites apical integrate","basal neurons"),("sensory integrate apical","signals neurons")]}
    rows={k:[] for k in spec};assert _identity(core)==anchor
    with core.evaluation_context(strict_content=True):
        settle=settle_quiet(core,QuietPolicy(8,.10));prepared=_identity(core)
        for group,items in spec.items():
            for prompt,lexical_prefix in items:
                with core.evaluation_context(strict_content=True),context_transport_trial(core,POLICIES["native"]) as trace:
                    before=int(core.chemistry.tick);q=_prepare(core,prompt);prep=int(core.chemistry.tick)-before
                    prefix=core.encode_text(lexical_prefix)
                    for pos in range(len(prefix)+1):
                        receipt=_native_distribution(core,q,prefix[:pos],pos)
                        x,raw=_read_row(core,receipt,trace)
                        key=data_sha256([prompt,lexical_prefix,pos])
                        rows[group].append(dict(**raw,key=key,group=group,anchor_sha256=anchor,source_sha256=source,
                            prompt=prompt,prefix=prefix[:pos],position=pos,feature=x.tolist() if x is not None else None,
                            preparation_ticks=prep if pos==0 else 0,physical_tick_ids=receipt["physical_tick_ids"]))
                assert _identity(core)==prepared
    assert _identity(core)==anchor
    return rows

def run(seed):
    c,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,indices=curriculum(c,old,2,"cam_drift_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init)
        old_train=capture_wave(c,make,indices,init,source,plan);_same_exposure(pilot,old_train)
        state=c.export_runtime_state();old_anchor=data_sha256(state);loop=c.spiking_language_loop
        bank_sha=data_sha256(loop.cam_event_replay_bank);historical=[dict(**{k:v for k,v in x.items() if k!="feature"},feature=x["feature"].tolist()) for x in loop.cam_event_replay_bank]
        before=observations(c,old_anchor,source)
        old_baseline=evaluate(c,{"old":old},("native",))
        make,indices=curriculum(c,wave,2,"cam_drift_new")
        pilot,plan=_wave(c,make,indices,2,old_anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,old_anchor)
        new_train=mistake_wave(c,make,indices,2,old_anchor,source,plan,MistakePolicy("observe"));_same_exposure(pilot,new_train)
        post=c.export_runtime_state();anchor=data_sha256(post);after=observations(c,anchor,source)
        assert data_sha256(loop.cam_event_replay_bank)==bank_sha
        fit={k:before[k] for k in ("fit","dev")};fit2={k:after[k] for k in ("fit","dev")}
        forward,reverse,cal=calibrate_alignment(fit,fit2,old_anchor=old_anchor,new_anchor=anchor,source_sha256=source)
        U,V,test_keys,drop=_paired(before["test"],after["test"],"test")
        assert not test_keys & {x["key"] for k in ("fit","dev") for x in before[k]}
        heldout=dict(count=len(U),dropped=drop,identity=geometry_error(U,V),aligned=geometry_error(forward.transform(U),V),
            reverse_identity=geometry_error(V,U),reverse_aligned=geometry_error(reverse.transform(V),U))
        groups={"old":old,"new_train_probe":new_probe,"fresh":fresh};control=evaluate(c,groups,("native",));result={}
        # Fixed actual history IDs chosen from source bank without any use of
        # current evaluation labels or paired geometric test score.
        ix=list(range(len(historical)));random.Random(seed+4041).shuffle(ix);ix=tuple(ix[:min(16,len(ix))])
        for mode in ("raw","aligned_gate","aligned_diagnostic"):
            replay=apply_aligned_replay(c,before=fit,after=fit2,old_anchor=old_anchor,anchor_sha256=anchor,
                source_sha256=source,bank_sha256=bank_sha,indices=ix,mode=mode,disposable=True)
            evaluated=evaluate(c,groups,("native",));result[mode]=dict(replay=replay,evaluation=evaluated)
            print(seed,mode,cal["admitted"],cal["dev_identity"],cal["dev_aligned"],heldout["identity"],heldout["aligned"],
                  [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
            restore(post,anchor)
        return dict(seed=seed,source_sha256=source,old_anchor=old_anchor,new_anchor=anchor,before=before,after=after,
            calibration=cal,heldout=heldout,bank_sha256=bank_sha,historical_bank=historical,indices=ix,old_training=old_train,
            old_baseline=old_baseline,new_training=new_train,new_pilot=pilot,ordinary_no_replay=control,arms=result,initial_restored=True)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[223,227,229]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_PAIRED_DRIFT_ALIGNMENT_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
