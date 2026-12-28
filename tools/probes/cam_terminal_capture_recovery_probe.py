"""Actual TRAIN-only conditional terminal recovery with exact prefix preservation.

Collect a complete cap-zero bank. Re-run only the TRAIN rows with eventless
terminal conditionals from the same disposable owner. Keep baseline rows
unless the actual cap candidate starts from an exact silent primary prefix
and then produces a fresh zonal event. Held free generation always uses the
same pre-existing cap-one controller.
"""
import argparse,json,time
from pathlib import Path
import torch

from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect,collect_split,fit_bank
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_native_retry_bank_probe import eval_arm
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,apply_sparse_terminal_margin
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

CAPS=(0,1,2,4)

def minimum_train_cap(arms):
    """Choose the least certified TRAIN cap; never consult a held outcome.

    No-write admission failure or certified infeasibility is not a candidate.
    A verified already-satisfied original W also qualifies without a write.
    """
    if set(arms)!={f"cap{n}" for n in CAPS}:raise ValueError("Exact bounded cap inventory required")
    for cap in CAPS:
        a=arms[f"cap{cap}"]
        if a["cap"]!=cap:raise ValueError("Inconsistent cap declaration")
        u=a["update"]
        if u is not None and u["status"] in ("certified_feasible","already_satisfied"):
            if not a["selected"] or not a["protected"] or u["protected_exact"] is not True:
                raise ValueError("Missing complete protected TRAIN witness")
            return cap
    return None

def recovery_decision(base,candidate):
    """Only direct fresh recovery after an unchanged silent primary window.

    Never use a target/argmax to select recovery; downstream admission and
    natural EOS qualification remain exactly the original fit-bank contract.
    """
    if base["eventful"]:raise ValueError("Only originally silent terminal rows may be challenged")
    if base["pos"]!=1 or candidate["pos"]!=1 or base["prefix"]!=candidate["prefix"] or base["q_sha"]!=candidate["q_sha"]:
        raise ValueError("Mismatched conditional window")
    windows=candidate["delivery"]["dwell"].get("recovery_windows",[])
    if not windows:raise ValueError("No actual recovery window receipt")
    first=windows[0];n=first["actual_ticks"]
    prefix_exact=(len(base["ticks"])==n and base["ticks"]==candidate["ticks"][:n]
                  and base["source_frame_sha256"]==candidate["source_frame_sha256"][:n])
    direct=not first["final_zonal_event"] and any(w["final_zonal_event"] for w in windows[1:])
    adopted=bool(prefix_exact and direct and candidate["eventful"])
    return dict(primary_prefix_exact=prefix_exact,direct_recovery=direct,adopted=adopted,
                status="direct_adopted" if adopted else "nonidentical_primary" if not prefix_exact else "no_direct_recovery")

def compare_preterminal(base,other):
    # All caller scope, first actual distribution, free generation, legal
    # teacher prefix and terminal cue before cortical presentation must match.
    for k in ("key","world","prompt","expected","label","target","retry","valid_at","known_at","bucket_mode","token_events","warm","decision","free","observed","cues"):
        assert base[k]==other[k],k
    assert base["conditional"][0]==other["conditional"][0]
    assert base["conditional"][1]["prefix"]==other["conditional"][1]["prefix"]

def run(seed,variant):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed,variant=variant)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    availability=AvailabilityPolicy("epistemic_split_source",1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick);state=c.export_runtime_state()
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-retry-controller",seed,manifest]),disposable=True)
        W0=c.spiking_language_loop.w_projector.detach().clone();next_id=c.encode_text("next")[0]
        base=collect_split(c,index,keys,TRAIN_KEYS,end,availability,capture_terminal_delivery=True)
        assert _identity(c)==anchor
        updated={};arms={}
        for cap in CAPS:
            adopted=[];attempts=[];fit=list(base)
            if cap:
                for i,b in enumerate(base):
                    if not b["conditional"][0]["eventful"] or b["conditional"][1]["eventful"]:continue
                    other=collect(c,index,keys[b["key"]],b["key"],b["world"],b["valid_at"],b["known_at"],terminal=True,
                        bucket_mode=b["bucket_mode"],events=b["token_events"],policy=availability,retry=b["retry"],recovery_windows=0,
                        terminal_recovery_windows=cap,capture_terminal_delivery=True)
                    compare_preterminal(b,other)
                    decision=recovery_decision(b["conditional"][1],other["conditional"][1])
                    attempts.append(dict(index=i,receipt=decision,row=other))
                    if decision["adopted"]:fit[i]=other;adopted.append(i)
                assert _identity(c)==anchor
            bank,admission=fit_bank(c,fit);selected=[];protected=[];update=None;elapsed=0.
            if bank is not None:
                X,Y,_,selected,_=bank
                qualified=[r for r in fit if r["world"] in ("A","B") and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
                protected=[(r["key"],r["world"],1) for r in qualified];T=torch.tensor([r["conditional"][1]["feature"] for r in qualified],dtype=torch.float32)
                if len(T):
                    if cap and arms["cap0"]["update"] is not None:
                        assert set(map(tuple,arms["cap0"]["selected"]))<=set(map(tuple,selected))
                        assert set(map(tuple,arms["cap0"]["protected"]))<=set(map(tuple,protected))
                    st=time.monotonic();update=apply_sparse_terminal_margin(c,policy=SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048,polish_rounds=4),X=X,Y=Y,T=T,
                        bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True);elapsed=time.monotonic()-st
            W1=c.spiking_language_loop.w_projector.detach().clone();trained=_identity(c)
            rows=eval_arm(c,index,keys,end,availability,trained,next_id)
            arms[f"cap{cap}"]=dict(anchor=trained,update=update,projector=W1.tolist(),rows=rows,fit=fit,admission=admission,selected=selected,protected=protected,
                                      solver_seconds=elapsed,cap=cap,attempts=attempts,adopted=adopted)
            c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
            print(seed,variant,cap,"attempts",len(attempts),"adopted",len(adopted),"admission",admission,
                  "certificate",None if update is None else update["status"],"held",[(r["world"],r["arms"]["learned_phase_aligned"]["outcome"]["raw_output"]) for r in rows],flush=True)
        return dict(seed=seed,fixture_variant=variant,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,
                    anchor=anchor,initial_restored=True,start_projector=W0.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=next_id,arms=arms,recovery_windows=1,guard_iterations=2048)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True);p.add_argument("--fixture-variant",choices=("standard","alternate_labels"),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=run(a.seed,a.fixture_variant)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_SELECTIVE_TERMINAL_CAPTURE_RECOVERY",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
