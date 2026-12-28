"""Actual historical SLL gradient coresets at two observed native anchors."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate
from tools.probes.cam_native_phase37 import capture_wave
from tools.probes.cam_native_phase36 import mistake_wave
from ziwago.research.cam_mistake_projector import MistakePolicy
from ziwago.research.cam_gradient_coreset import apply_gradient_coreset
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def run(seed):
    c,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,indices=curriculum(c,old,2,"cam_coreset_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init)
        old_train=capture_wave(c,make,indices,init,source,plan);_same_exposure(pilot,old_train)
        state=c.export_runtime_state();old_anchor=data_sha256(state);loop=c.spiking_language_loop
        reference_W=loop.w_projector.detach().clone();reference_sha=data_sha256(reference_W)
        bank_sha=data_sha256(loop.cam_event_replay_bank);historical=[dict(**{k:v for k,v in x.items() if k!="feature"},feature=x["feature"].tolist()) for x in loop.cam_event_replay_bank]
        old_baseline=evaluate(c,{"old":old},("native",))
        make,indices=curriculum(c,wave,2,"cam_coreset_new")
        pilot,plan=_wave(c,make,indices,2,old_anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,old_anchor)
        new_train=mistake_wave(c,make,indices,2,old_anchor,source,plan,MistakePolicy("observe"));_same_exposure(pilot,new_train)
        post=c.export_runtime_state();anchor=data_sha256(post);assert data_sha256(loop.cam_event_replay_bank)==bank_sha
        groups={"old":old,"new_train_probe":new_probe,"fresh":fresh};control=evaluate(c,groups,("native",));result={}
        for mode in ("uniform","error","gram","dual_gram"):
            replay=apply_gradient_coreset(c,mode=mode,budget=16,seed=seed,reference_W=reference_W,reference_sha256=reference_sha,
                anchor_sha256=anchor,source_sha256=source,bank_sha256=bank_sha,disposable=True)
            evaluated=evaluate(c,groups,("native",));result[mode]=dict(replay=replay,evaluation=evaluated)
            print(seed,mode,replay["objective"],[(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
            restore(post,anchor)
        return dict(seed=seed,source_sha256=source,old_anchor=old_anchor,new_anchor=anchor,reference_W=reference_W.tolist(),reference_sha256=reference_sha,
            bank_sha256=bank_sha,historical_bank=historical,old_training=old_train,old_baseline=old_baseline,new_training=new_train,new_pilot=pilot,
            ordinary_no_replay=control,arms=result,initial_restored=True)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[281,283,293]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_LOCAL_GRADIENT_CORESET",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
