"""Actual native CE with fixed observed old-feature protected margin floors."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,MODULES,inventory,evaluate
from tools.probes.cam_native_phase37 import capture_wave
from ziwago.research.cam_yoked_training import yoked_training_trial,training_manifest
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_historic_margin import historical_margin_trial
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def step_wave(c,make,indices,wave_idx,anchor,source,plan,mode,bank,seed):
    pairs=make();m=training_manifest(pairs,MODULES,wave_idx,"native")
    positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1));start=int(c.chemistry.tick)
    with yoked_training_trial(c,mode="active",positions=positions,training_sha256=m,anchor_sha256=anchor,source_sha256=source,disposable=True,plan=plan) as physical,training_transport_trial(
        c,policy=POLICIES["native"],train_pairs=pairs,training_sha256=m,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries,fork_training_trial(
        c,policy=ForkCreditPolicy(0.,.15,.5,True),train_pairs=pairs,fork_indices=indices,training_sha256=m,anchor_sha256=anchor,source_sha256=source,disposable=True) as credit,historical_margin_trial(
        c,mode=mode,anchor_sha256=anchor,source_sha256=source,training_sha256=m,bank_sha256=bank,seed=seed,disposable=True) as steps:
        result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave_idx,training_modules=MODULES)
    return dict(manifest=m,physical_ticks=int(c.chemistry.tick)-start,updates=result["spiking_token_updates"],query_receipts=queries,
        physical_receipts=physical,credit_receipts=credit,steps=steps)

def run(seed):
    c,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,indices=curriculum(c,old,2,"cam_historic_margin_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init)
        old_train=capture_wave(c,make,indices,init,source,plan);_same_exposure(pilot,old_train)
        state=c.export_runtime_state();anchor=data_sha256(state);bank=data_sha256(c.spiking_language_loop.cam_event_replay_bank);baseline=evaluate(c,{"old":old},("native",))
        make,indices=curriculum(c,wave[:6],1,"cam_historic_margin_new")
        pilot,plan=_wave(c,make,indices,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,anchor);arms={}
        for mode in ("native","random","vulnerable","all"):
            t=step_wave(c,make,indices,2,anchor,source,plan,mode,bank,seed);_same_exposure(pilot,t)
            evaluated=evaluate(c,{"old":old,"new_train_probe":new_probe[:3],"fresh":fresh},("native",))
            arms[mode]=dict(training=t,evaluation=evaluated)
            print(seed,mode,len(t["steps"]["eligible"]),len(t["steps"]["selected"]),len(t["steps"]["rows"]),sum(x["actual_gain"]==0 for x in t["steps"]["rows"]),
                [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
            restore(state,anchor)
        return dict(seed=seed,source_sha256=source,old_training=old_train,old_baseline=baseline,new_pilot=pilot,arms=arms,initial_restored=True)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[463,467,479]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_HISTORICAL_FEATURE_MARGIN",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
