"""Native TRAIN action augmentation preserving original bank and terminal guard.

Actual strict-scope incomplete/invalid captures, both conditional events.
Original sparse fit vs retry augmentation vs retry+invalid augmentation, same
W0 and full-vocabulary norm/guard. No default, no held labels, no G3.
"""
import argparse,json,time
from pathlib import Path
import torch

from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect,collect_split,fit_bank
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_native_retry_bank_probe import eval_arm,strict_capture
from tools.probes.cam_action_augmentation_selection import select_augmentation
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,apply_sparse_terminal_margin
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def strict_invalid_capture(c,index,keys,end,policy):
    rows=[]
    for j in TRAIN_KEYS:
        for world,valid,known in (("conflict",25,end),("unknown",35,end),("future",5,0)):
            r=collect(c,index,keys[j],j,"strict_invalid_"+world,valid,known,terminal=True,bucket_mode="native",events=True,policy=policy,recovery_windows=1)
            assert r["expected"] is None and r["decision"]["status"]==("conflict" if world=="conflict" else "unknown")
            rows.append(r)
    return rows

def run(seed):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    availability=AvailabilityPolicy("epistemic_simplex",1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick);state=c.export_runtime_state()
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-retry-controller",seed,manifest]),disposable=True)
        W0=c.spiking_language_loop.w_projector.detach().clone()
        fit=collect_split(c,index,keys,TRAIN_KEYS,end,availability)
        bank,admission=fit_bank(c,fit);base_selected=[];protected=[];T=None
        checked,retries=strict_capture(c,index,keys,end,availability)
        invalid=strict_invalid_capture(c,index,keys,end,availability)
        if bank is not None:
            X,Y,_,base_selected,_=bank
            qualified=[r for r in fit if r["world"] in ("A","B") and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
            protected=[(r["key"],r["world"],1) for r in qualified];T=torch.tensor([r["conditional"][1]["feature"] for r in qualified],dtype=torch.float32)
            retry_pick,all_pick=select_augmentation(fit,base_selected,retries,invalid,train_keys=TRAIN_KEYS)
        else:retry_pick=[];all_pick=[]
        assert _identity(c)==anchor
        arms={};next_id=c.encode_text("next")[0];eos_col=c.spiking_language_loop.token_to_col[c.eos_token_id]
        for mode,extra in (("original",[]),("retry_augmented",retry_pick),("all_augmented",all_pick)):
            update=None;elapsed=0.;selected=list(base_selected)
            if bank is not None and len(T):
                XX=X;YY=Y
                if extra:
                    XX=torch.cat((X,torch.tensor([o["feature"] for r in extra for o in r["conditional"]],dtype=torch.float32)))
                    YY=torch.cat((Y,torch.tensor([c.spiking_language_loop.token_to_col[r["target"]] if p==0 else eos_col for r in extra for p in (0,1)],dtype=torch.long)))
                    selected += [(r["key"],r["world"],p) for r in extra for p in (0,1)]
                assert len(XX)<=48 and selected[:len(base_selected)]==base_selected
                st=time.monotonic()
                update=apply_sparse_terminal_margin(c,policy=SparseTerminalPolicy(inner_iterations=2048,fit_cap=48 if extra else 32),X=XX,Y=YY,T=T,
                    bank_sha256=data_sha256([XX,YY,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
                elapsed=time.monotonic()-st
            W1=c.spiking_language_loop.w_projector.detach().clone();trained=_identity(c)
            rows=eval_arm(c,index,keys,end,availability,trained,next_id)
            arms[mode]=dict(anchor=trained,update=update,projector=W1.tolist(),rows=rows,fit=fit+extra,admission=admission,selected=selected,protected=protected,solver_seconds=elapsed)
            c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
        for arm in ("retry_augmented","all_augmented"):
            for a,b in zip(arms["original"]["rows"],arms[arm]["rows"],strict=True):
                x=a["arms"]["none_fixed"]["first"];y=b["arms"]["none_fixed"]["first"]
                assert x["warm"]==y["warm"] and x["cues"][0]==y["cues"][0] and x["decision"]==y["decision"]
        print(seed,len(base_selected),[(r["key"],r["world"]) for r in all_pick],[(k,None if a["update"] is None else a["update"]["status"],
            [(r["key"],r["world"],r["arms"]["learned_phase_aligned"]["outcome"]["raw_output"]) for r in a["rows"]]) for k,a in arms.items()],flush=True)
        return dict(seed=seed,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,
                    anchor=anchor,initial_restored=True,start_projector=W0.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=next_id,arms=arms,
                    strict_checked=checked,strict_retries=retries,strict_invalid=invalid,retry_picked=[(r["key"],r["world"]) for r in retry_pick],
                    all_picked=[(r["key"],r["world"]) for r in all_pick],recovery_windows=1,guard_iterations=2048)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1283,1289,1291]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require new output and bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_ACTION_BANK_AUGMENTATION",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
