"""Actual guarded native single-retry controller vs same-budget controls.

Every arm separately executes the first physical stage and returns identical
raw receipts from the same receiver. Only action policy differs. Held keys
never enter fit; all seeds incl no-write admissions retained.
"""
import argparse,json
from pathlib import Path
import torch

from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect_split,fit_bank
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_terminal_margin_credit import TerminalMarginPolicy,apply_terminal_margin
from ziwago.research.cam_native_retry_controller import NativeRetryPolicy,run_native_retry
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

ARMS=("none","learned","eligible","always")
WORLDS=(("A",5,True),("B",15,True),("unknown",35,True),("conflict",25,True),("future",5,True),("pending",5,False))

def first_digest(r):
    # All actual data, including raw logits/frames, same prompt/query and
    # state before/after. Never compare only an answer label.
    return data_sha256(r["first"])

def run(seed,*,recovery_windows=1,guard_iterations=8192):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    availability=AvailabilityPolicy("epistemic_simplex",1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick)
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-retry-controller",seed,manifest]),disposable=True)
        W0=c.spiking_language_loop.w_projector.detach().clone()
        fit=collect_split(c,index,keys,TRAIN_KEYS,end,availability)
        bank,admission=fit_bank(c,fit);update=None;selected=[];protected=[]
        if bank is not None:
            X,Y,_,selected,_=bank
            qualified=[r for r in fit if r["world"] in ("A","B") and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
            protected=[(r["key"],r["world"],1) for r in qualified]
            T=torch.tensor([r["conditional"][1]["feature"] for r in qualified],dtype=torch.float32)
            update=apply_terminal_margin(c,policy=TerminalMarginPolicy(max_iterations=guard_iterations),X=X,Y=Y,T=T,bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
        W1=c.spiking_language_loop.w_projector.detach().clone()
        trained=_identity(c);next_id=c.encode_text("next")[0]
        rows=[]
        for j in HELD_KEYS:
            for world,v,events in WORLDS:
                cutoff=0 if world=="future" else end
                prompt=f"cuefam{j} corge";res=index.ledger.query(keys[j],valid_at=v,known_at=cutoff)
                expected=res.value if res.status=="known" else None
                arms={}
                for mode in ARMS:
                    r=run_native_retry(c,index,keys[j],valid_at=v,known_at=cutoff,prompt=prompt,next_token_id=next_id,
                        policy=NativeRetryPolicy(mode=mode,first_events=events,recovery_windows=recovery_windows,availability=availability),
                        anchor_sha256=trained,source_sha256=source,disposable=True)
                    assert _identity(c)==trained
                    arms[mode]=r
                # Independently re-executed first stage, exact observed raw
                # evidence and real phase paths must match across all arms.
                assert len({first_digest(r) for r in arms.values()})==1
                second=[r["second"] for r in arms.values() if r["second"] is not None]
                assert len({data_sha256(s) for s in second})<=1
                rows.append(dict(key=j,world=world,expected=expected,target=None if expected is None else c.encode_text(expected)[0],arms=arms))
        print(seed,None if update is None else update["status"],[(r["key"],r["world"],r["arms"]["learned"]["first"]["cues"][0]["state"],
              r["arms"]["learned"]["first"]["free"]["observed_output"],r["arms"]["learned"]["actual_retry_count"],
              r["arms"]["learned"]["outcome"]["raw_output"]) for r in rows],flush=True)
        return dict(seed=seed,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,
                    anchor=trained,initial_restored=True,fit=fit,admission=admission,selected=selected,protected=protected,update=update,
                    start_projector=W0.tolist(),projector=W1.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=next_id,rows=rows,
                    recovery_windows=recovery_windows,guard_iterations=guard_iterations)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1181,1187,1193]);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--recovery-windows",type=int,choices=(0,1),default=1);p.add_argument("--guard-iterations",type=int,choices=(2048,8192),default=8192);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require new output and bounded seeds")
    rows=[run(s,recovery_windows=a.recovery_windows,guard_iterations=a.guard_iterations) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_BOUNDED_RETRY_CONTROLLER",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
