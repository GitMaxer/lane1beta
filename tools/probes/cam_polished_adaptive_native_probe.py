"""Actual native first-feasible, polished R2, reserve-aware adaptive W-only.

Same TRAIN bank, W0, full terminal guard; actual positive polished proof and
radius qualification use TRAIN only. Explicit disposable owner writes once
per arm. Matched raw native held controls, no large owner or G3.
"""
import argparse,json,time
from pathlib import Path
from dataclasses import replace
import torch

from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect_split,fit_bank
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
from ziwago.research.cam_adaptive_terminal_radius import AdaptiveRadiusPolicy,qualify_adaptive_radius,verified_slack
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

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
        bank,admission=fit_bank(c,fit);selected=[];protected=[];T=None;qualification=None;candidate=None;qual_seconds=0.
        pol=SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048,polish_rounds=4)
        ap=AdaptiveRadiusPolicy(reference=pol)
        if bank is not None:
            X,Y,_,selected,_=bank
            qualified=[r for r in fit if r["world"] in ("A","B") and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
            protected=[(r["key"],r["world"],1) for r in qualified];T=torch.tensor([r["conditional"][1]["feature"] for r in qualified],dtype=torch.float32)
            if len(T):
                st=time.monotonic();candidate,qualification=qualify_adaptive_radius(W0,X,Y,T,c.spiking_language_loop.token_to_col[c.eos_token_id],ap);qual_seconds=time.monotonic()-st
                assert _identity(c)==anchor
        arms={};next_id=c.encode_text("next")[0]
        for mode,policy in (("first_feasible",replace(pol,polish_rounds=0)),("polished",pol),
                           ("adaptive",replace(pol,radius=qualification["selected_radius"]) if qualification and qualification["selected_radius"] is not None else None)):
            update=None;elapsed=0.
            if bank is not None and len(T) and policy is not None:
                st=time.monotonic();update=apply_sparse_terminal_margin(c,policy=policy,X=X,Y=Y,T=T,bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True);elapsed=time.monotonic()-st
                if mode=="adaptive":
                    assert candidate is not None and update["status"]=="certified_feasible"
                    assert update["projector_after_sha256"]==data_sha256(candidate)
                    assert verified_slack(update["detached_solver"])>=qualification["target_slack"]
                if mode=="polished" and qualification is not None:
                    assert update["detached_solver"]==qualification["reference"]
            W1=c.spiking_language_loop.w_projector.detach().clone();trained=_identity(c)
            rows=eval_arm(c,index,keys,end,availability,trained,next_id)
            arms[mode]=dict(anchor=trained,update=update,projector=W1.tolist(),rows=rows,fit=fit,admission=admission,selected=selected,protected=protected,solver_seconds=elapsed)
            c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
        for arm in ("polished","adaptive"):
            for a,b in zip(arms["first_feasible"]["rows"],arms[arm]["rows"],strict=True):
                x=a["arms"]["none_fixed"]["first"];y=b["arms"]["none_fixed"]["first"]
                assert x["warm"]==y["warm"] and x["cues"][0]==y["cues"][0] and x["decision"]==y["decision"]
        print(seed,None if qualification is None else (qualification["certified_lower"],qualification["certified_upper"],qualification["target_slack"]),
            [(k,None if a["update"] is None else (a["update"]["status"],round(verified_slack(a["update"]["detached_solver"]) or -1,6)),
            [(r["key"],r["world"],r["arms"]["learned_phase_aligned"]["outcome"]["raw_output"]) for r in a["rows"]]) for k,a in arms.items()],flush=True)
        return dict(seed=seed,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,
                    anchor=anchor,initial_restored=True,start_projector=W0.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=next_id,arms=arms,
                    adaptive_qualification=qualification,qualification_seconds=qual_seconds,recovery_windows=1,guard_iterations=2048)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1297,1301,1303]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require new output and bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_POLISHED_ADAPTIVE_TERMINAL_TRANSFER",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
