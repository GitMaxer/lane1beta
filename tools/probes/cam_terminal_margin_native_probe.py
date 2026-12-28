"""Actual native 4x256 guarded full-vocab local credit, held refusal/retry transfer."""
import argparse,json
from pathlib import Path
import torch

from tools.probes.cam_epistemic_transfer_probe import (fixture,collect,collect_split,fit_bank,recovery_pair,
                                                      TRAIN_KEYS,HELD_KEYS,WORLDS)
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy,solve as exact_solve
from ziwago.research.cam_terminal_margin_credit import TerminalMarginPolicy,apply_terminal_margin
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

POLICIES=(AvailabilityPolicy("epistemic",1.),AvailabilityPolicy("epistemic_simplex",1.))

def run(seed,policies=POLICIES,*,adverse=False,controls=True,all_known_terminals=False,max_iterations=2048,terminal_recovery_controls=()):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);state=c.export_runtime_state();index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["terminal-margin-native",seed,manifest]),disposable=True)
        end=int(c.chemistry.tick)
        records=[dict(episode_id=b.episode_id,record_id=b.record.record_id,value=b.record.value,acquired=b.record.acquired_at) for b in index.bindings]
        old_W=c.spiking_language_loop.w_projector.detach().clone();arms={}
        for policy in policies:
            fit=collect_split(c,index,keys,TRAIN_KEYS,end,policy)
            bank,admission=fit_bank(c,fit)
            # Held observations are evaluation only; the candidate is selected on TRAIN bank.
            before=collect_split(c,index,keys,HELD_KEYS,end,policy)
            update=None;after=[];ablations=[];selected=[];protected=[];recovery=[];adverse_results=[];repeat=None;exact=None;terminal_recovery=[]
            if bank is not None:
                X,Y,T,selected,protected=bank
                if all_known_terminals:
                    # Protect real known EOS rows even when the answer pair
                    # was incomplete due to an actual source miss. This adds
                    # no first-token target nor held row.
                    qualified=[r for r in fit if r["world"] in ("A","B") and r["expected"] is not None
                               and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
                    protected=[(r["key"],r["world"],1) for r in qualified]
                    T=torch.tensor([r["conditional"][1]["feature"] for r in qualified],dtype=torch.float32)
                    assert 1<=len(T)<=8
                bank_sha=data_sha256([X,Y,T])
                _,exact=exact_solve(old_W,X,Y,T,MaxMinPolicy(row_contract="diverse"))
                def apply(p,anchor_sha):
                    return apply_terminal_margin(c,policy=p,X=X,Y=Y,T=T,bank_sha256=bank_sha,
                                                anchor_sha256=anchor_sha,source_sha256=source,disposable=True)
                if adverse:
                    for p in (TerminalMarginPolicy(terminal_fraction=.75,terminal_drift_cap=.001),
                              TerminalMarginPolicy(max_iterations=1)):
                        a=apply(p,anchor)
                        # Record actual rejected bank; if a surprising admitted
                        # treatment arises, restore and keep its disposition separate.
                        adverse_results.append(dict(policy=p.__dict__,receipt=a,owner_same=_identity(c)==anchor))
                        if a["actual_projector_atomic_writes"]:
                            c.load_runtime_state(state,remove_missing_attributes=True)
                        assert _identity(c)==anchor
                update=apply(TerminalMarginPolicy(max_iterations=max_iterations),anchor)
                if update["actual_projector_atomic_writes"]:
                    trained=_identity(c)
                    # Same frozen bank is now already satisfied; no second W write.
                    repeat=apply(TerminalMarginPolicy(max_iterations=max_iterations),trained)
                    assert repeat["status"]=="already_satisfied" and repeat["actual_projector_atomic_writes"]==0 and _identity(c)==trained
                    after=collect_split(c,index,keys,range(6),end,policy)
                    if controls:
                        variants=[AvailabilityPolicy("signed",1.),AvailabilityPolicy("constant",1.),AvailabilityPolicy()]
                        if policy.mode in ("epistemic","epistemic_simplex"):variants.insert(0,AvailabilityPolicy(policy.mode+"_permuted",1.))
                        for ab in variants:
                            ablations+=collect_split(c,index,keys,HELD_KEYS,end,ab,terminal=False)
                        for j in HELD_KEYS:
                            ablations.append(collect(c,index,keys[j],j,"future",5,0,policy=policy))
                            for w,v in WORLDS:
                                ablations.append(collect(c,index,keys[j],j,w,v,end,policy=policy,bucket_mode="native"))
                    for cap in terminal_recovery_controls:
                        # Same actual installed W, independent case rollback:
                        # native physical recovery only when a mesh event is
                        # absent, with no artificial terminal/EOS selection.
                        terminal_recovery.extend(collect_split(c,index,keys,HELD_KEYS,end,policy,recovery_windows=cap))
                    assert _identity(c)==trained
            if policy.mode in ("epistemic","epistemic_simplex"):
                recover_anchor=_identity(c)
                recovery=[recovery_pair(c,index,keys[j],j,w,v,end,policy) for j in HELD_KEYS for w,v in (("A",5),("B",15),("unknown",35))]
                assert _identity(c)==recover_anchor
            arms[policy.mode]=dict(recovery=recovery,fit=fit,before=before,after=after,controls=ablations,update=update,selected=selected,
                                   protected=protected,admission=admission,projector=c.spiking_language_loop.w_projector.tolist(),
                                   exact_reference=exact,adverse=adverse_results,repeat=repeat,
                                   protection_scope="all_known_eos_rows" if all_known_terminals else "admitted_answer_pairs",
                                   terminal_recovery_controls=terminal_recovery,solver_iteration_budget=max_iterations)
            print(seed,policy.mode,admission,None if update is None else (update["status"],round(update["dual_upper"],4),round(update["native_fp32_primal_lower"],4)),
                  [(r["key"],r["world"],r["cues"][0]["state"],r["free"]["observed_output"]) for r in after if r["key"] in HELD_KEYS],flush=True)
            c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
        return dict(seed=seed,geometry=[4,256,2],source_sha256=source,anchor=anchor,train_ticks=end,chronology=chrono,records=records,specs=specs,
                    train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,start_projector=old_W.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=c.encode_text("next")[0],arms=arms,initial_restored=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1141,1151,1153]);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",nargs="+",choices=("constant","signed","epistemic","epistemic_simplex"),default=[p.mode for p in POLICIES]);p.add_argument("--adverse",action="store_true");p.add_argument("--no-controls",action="store_true");p.add_argument("--all-known-terminals",action="store_true");p.add_argument("--max-iterations",type=int,default=2048);p.add_argument("--terminal-recovery-controls",type=int,nargs="*",default=[]);a=p.parse_args()
    if not 1<=a.max_iterations<=8192 or len(set(a.terminal_recovery_controls))!=len(a.terminal_recovery_controls) or any(c not in (1,2) for c in a.terminal_recovery_controls):p.error("Bounded explicit experimental controls required")
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or len(a.modes)!=len(set(a.modes)):p.error("Require new output and unique bounded seeds/modes")
    rows=[run(s,tuple(AvailabilityPolicy(mode,1.) for mode in a.modes),adverse=a.adverse,controls=not a.no_controls,all_known_terminals=a.all_known_terminals,max_iterations=a.max_iterations,terminal_recovery_controls=tuple(a.terminal_recovery_controls)) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_CERTIFIED_TERMINAL_MARGIN_TRANSFER",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
