"""Actual larger native representation trust-scale study."""
import argparse,json
from pathlib import Path
from contextlib import nullcontext
from tools.probes.cam_native_phase66 import build_scaled,tensor_bank
from tools.probes.cam_native_phase9 import curriculum,_wave,_same_exposure,POLICIES,MODULES,inventory,evaluate
from ziwago.research.cam_yoked_training import yoked_training_trial,training_manifest
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_representation_trust import representation_trust_trial
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def step_wave(c,make,indices,anchor,source,plan,mode):
    pairs=make();m=training_manifest(pairs,MODULES,2,"native")
    positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1));start=int(c.chemistry.tick)
    with yoked_training_trial(c,mode="active",positions=positions,training_sha256=m,anchor_sha256=anchor,source_sha256=source,disposable=True,plan=plan) as physical,training_transport_trial(
        c,policy=POLICIES["native"],train_pairs=pairs,training_sha256=m,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries,fork_training_trial(
        c,policy=ForkCreditPolicy(.5,.15,.5,True),train_pairs=pairs,fork_indices=indices,training_sha256=m,anchor_sha256=anchor,source_sha256=source,disposable=True) as credit:
        scope=nullcontext(None) if mode=="freeze" else representation_trust_trial(c,mode=mode,anchor_sha256=anchor,source_sha256=source,training_sha256=m,disposable=True)
        with scope as rep:result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=2,training_modules=MODULES)
    return dict(manifest=m,physical_ticks=int(c.chemistry.tick)-start,updates=result["spiking_token_updates"],query_receipts=queries,
        physical_receipts=physical,credit_receipts=credit,representation=rep)
def run(seed):
    c,old=build_scaled(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,indices=curriculum(c,old,1,"cam_rep_trust_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init);oldt,_=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(pilot,oldt)
        state=c.export_runtime_state();digest=data_sha256(state);base=evaluate(c,{"old":old},("native",),max_seconds=600.)
        make,indices=curriculum(c,wave[:4],1,"cam_rep_trust_new")
        pilot,plan=_wave(c,make,indices,2,digest,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,digest);ref=tensor_bank(c);arms={}
        for mode in ("native","half","trust","freeze"):
            c.spiking_language_loop.representation_updates_enabled=mode!="freeze"
            anchor=_identity(c);t=step_wave(c,make,indices,anchor,source,plan,mode);_same_exposure(pilot,t)
            end=tensor_bank(c);delta={k:float((v-ref[k]).norm()) for k,v in end.items()}
            if mode=="freeze":assert delta["temporal"]==delta["mesh_encoder"]==0.
            result=evaluate(c,{"old":old,"new_train_probe":new_probe[:2],"fresh":fresh},("native",),max_seconds=600.)
            arms[mode]=dict(training=t,actual_weight_changes=delta,start_hashes={k:data_sha256(v) for k,v in ref.items()},
                            end_hashes={k:data_sha256(v) for k,v in end.items()},evaluation=result)
            print(seed,mode,delta["temporal"],delta["mesh_encoder"],[(k,v["conditional"]["correct_positions"],v["conditional"]["eventful_positions"]) for k,v in result["results"]["native"].items()],flush=True)
            restore(state,digest)
        return dict(seed=seed,source_sha256=source,geometry=dict(columns=4,neurons_per_column=256,top_k=2),old_training=oldt,old_baseline=base,new_pilot=pilot,arms=arms,initial_restored=True)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[727,733,739]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded native seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_SCALED_NATIVE_REPRESENTATION_TRUST",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
