"""Separate post-STOP-refusal native CONTINUE diagnostic.

Same fixed seed/panel/stock A acquisition, no threshold changes, no reseed.
Capture genuine first B content writer at its immediate native exit; complete
the stock wave only to obtain physical role receipts, then restore that
mid-batch owner exactly. No inference substitution or completed-wave claim.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import wraps
import hashlib
from pathlib import Path
import random

import numpy as np
import torch

from tools.probes.frontier_native_readout_trial import (
    ASSET_SHA, SEED, A_WAVES, A_PAIRS, Flat, Abstain, NativeFootprint,
    require, emit, hook, native_matrix, same_matrix, pair, train_wave,
    observe_train, public_rows, old_panel, local_loss, transaction, free_panel,
    make_cases, check_vocab, digest, data_sha256, runtime_source_sha256,
)
from tools.probes.frontier_dynamic_trust_region import Anchor, Policy, Readback, decide


def capture_content(core, case):
    ro = core.dendritic_plateau_readout
    original = ro._learn_readout_token
    captures, targets = [], []

    @wraps(original)
    def writer(d_nmda,q_norm,target_col,f_mod,auxiliary_logits=None):
        token=ro.col_to_tok[target_col]
        targets.append(token)
        if token!=case.target:
            return original(d_nmda,q_norm,target_col,f_mod,auxiliary_logits)
        before=native_matrix(ro)
        result=original(d_nmda,q_norm,target_col,f_mod,auxiliary_logits)
        # Exact physical owner at exit of the genuine first writer. No
        # hypothetical subtraction through the later EOS writer.
        snap=core.export_runtime_state()
        owner=digest(core)
        captures.append({"before":before,"after":native_matrix(ro),
            "d":d_nmda.detach().clone(),"q":q_norm.detach().clone(),
            "aux":None if auxiliary_logits is None else auxiliary_logits.detach().clone(),
            "col":int(target_col),"ids":tuple(ro.col_to_tok),"f_mod":float(f_mod),
            "stats":dict(result),"snapshot":snap,"mid_owner":owner})
        return result

    tick=int(core.chemistry.tick)
    with hook(ro,"_learn_readout_token",writer):
        result=train_wave(core,[pair(core,case)],4)
    statuses=result["pair_training_statuses"]
    receipts=statuses[0]["token_credit_receipts"] if len(statuses)==1 else []
    emit("stock_B_wave_receipts",case=case.key,ticks=int(core.chemistry.tick)-tick,
         roles=receipts,writer_tokens=targets,stock_terminal_owner=digest(core))
    require(targets==[case.target,core.eos_token_id] and len(captures)==1
            and len(receipts)==2,"missing actual B writer/physical roles")
    cap=captures[0];receipt=receipts[0]
    require(receipt["target_token_id"]==case.target and receipt["prefix_ids"]==[]
            and receipt["target_position"]==0 and receipt["mesh_event_available"] is True
            and receipt["loss_status"]=="scored","new CONTINUE credit unavailable")
    require(cap["stats"]["readout_token_updates"]>0 and cap["f_mod"]>0
            and bool(cap["d"].count_nonzero()) and cap["aux"] is not None,
            "no realized CONTINUE neural writer")
    cap["receipt"]=data_sha256({"native_credit":receipt,"d":cap["d"],"q":cap["q"],
        "aux":cap["aux"],"col":cap["col"],"ids":cap["ids"],
        "before":cap["before"],"after":cap["after"]})
    snap=cap.pop("snapshot")
    core.load_runtime_state(snap,remove_missing_attributes=True)
    del snap
    require(digest(core)==cap["mid_owner"]
            and same_matrix(core.dendritic_plateau_readout,cap["after"])
            and tuple(core.dendritic_plateau_readout.col_to_tok)==cap["ids"],
            "actual mid-writer owner restore mismatch")
    emit("mid_writer_restore",owner=cap["mid_owner"],exact=True,
        training_active=bool(core.life.training_active),native_credit=cap["receipt"],
        d_sha=data_sha256(cap["d"]),q_sha=data_sha256(cap["q"]),
        aux_sha=data_sha256(cap["aux"]),active_readout_tokens=list(cap["ids"]),
        local_update=cap["stats"]["readout_token_updates"],
        bank_updates=cap["stats"]["bank_token_updates"])
    return cap


def admit(core,cap,old_case,ids,reference):
    footprint=NativeFootprint(cap["before"],cap["after"],len(cap["ids"]),cap["col"])
    emit("footprint",**footprint.report())
    origin=digest(core)
    zeros=np.zeros(len(footprint.proposal))
    def observations():
        return observe_train(core,old_case,ids),local_loss(core,cap)
    (zero_rows,zero_loss),_,_=transaction(core,cap,footprint,zeros,observations)
    (stock_rows,stock_loss),stock_norm,_=transaction(core,cap,footprint,footprint.proposal,observations)
    radius=min(.2,float(np.linalg.norm(footprint.proposal)))
    require(radius>1e-7,"native stock write too small")
    policy=Policy(min_radius=min(.001,radius),max_radius=radius,
        fd_step=min(1e-4,radius/8),max_sweeps=64,max_trials=4)
    for scope,ref in (("fixed_pre_B",reference),("same_mid_writer_zero_control",zero_rows)):
        # Both plans fixed before executing the follow-up. Local zero anchor
        # is mechanical evidence only, not a recovery of pre-B retention.
        panel,tols=old_panel(old_case,ref,ref,data_sha256(public_rows(ref)))
        anchor=Anchor(panel,tols)
        def metrics(rows,loss):
            p,_=old_panel(old_case,rows,ref,data_sha256(public_rows(rows)))
            return {"old_ratio":max(abs(a.value-b.value)/t for a,b,t in zip(p.rows,panel.rows,tols)),
                    "local_content_loss":loss}
        emit("content_controls",scope=scope,zero=metrics(zero_rows,zero_loss),
            stock=metrics(stock_rows,stock_loss),stock_norm=stock_norm,
            zero_roles=public_rows(zero_rows),stock_roles=public_rows(stock_rows),
            owner=origin,restored=digest(core)==origin)
        calls=0
        def probe(delta):
            nonlocal calls
            calls+=1
            try:
                (rows,loss),real_norm,owner=transaction(core,cap,footprint,delta,observations,radius=radius)
            except Exception as exc:
                emit("content_trial_refusal",scope=scope,index=calls,reason=str(exc),restored=digest(core)==origin)
                raise
            require(owner==origin and digest(core)==origin,"trial owner not exact")
            receipt=data_sha256({"owner":owner,"rows":public_rows(rows),"loss":loss,"coefficients":delta.tolist()})
            p,_=old_panel(old_case,rows,ref,receipt)
            emit("content_trial_readback",scope=scope,index=calls,
                 coefficients=delta.tolist(),actual_norm=real_norm,owner=owner,restored=True,
                 **metrics(rows,loss))
            return Readback(p,origin,cap["receipt"],loss,True,True)
        dec=decide(anchor,footprint.proposal,probe=probe,origin=origin,
                    new_receipt=cap["receipt"],radius=radius,policy=policy)
        if digest(core)!=origin:
            raise RuntimeError("FAIL CLOSED: mid-writer owner changed")
        emit("content_decision",scope=scope,**asdict(dec),owner_restored=True,
             effect_only=True)
        if dec.accepted:
            (rows,loss),real_norm,_=transaction(core,cap,footprint,dec.update,observations,radius=radius)
            m=metrics(rows,loss)
            require(m["old_ratio"]<=1 and zero_loss-loss>=policy.min_gain,
                    "independent accepted CONTINUE repeat failed")
            emit("content_accepted_repeat",scope=scope,actual_norm=real_norm,
                 local_gain=zero_loss-loss,owner_restored=digest(core)==origin,
                 roles=public_rows(rows),**m)


def run(assets):
    for name,expected in ASSET_SHA.items():
        path=assets/"data"/"gpt2"/name
        require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==expected,
                "missing or wrong public GPT2 assets: "+name)
    core=Flat(root=assets,workers=1,cpu_threads=1,seed=SEED,
              cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);check_vocab(core,ids)
        cases=make_cases(core)
        A=[c for c in cases if c.family=="A"]
        A_train=[c for c in A if c.split=="train"]
        B_train=[c for c in cases if c.family=="B" and c.split=="train"]
        emit("start",mode="fresh_full_native_content_diagnostic",seed=SEED,vocab=len(ids),
             owner=digest(core),runtime=runtime_source_sha256(),asset_sha=ASSET_SHA,
             separately_preregistered_after_stop_refusal=True)
        initial=free_panel(core,A,ids,"content_initial_A")
        for wave in range(1,A_WAVES+1):
            schedule=[]
            for repetition in range(3):
                for j in range(2):
                    two=A_train[2*j:2*j+2];reverse=((wave-1)*3+repetition+j)%2==1
                    schedule.extend(two[::-1] if reverse else two)
            require(len(schedule)==A_PAIRS,"fixed schedule changed")
            tick=int(core.chemistry.tick)
            r=train_wave(core,[pair(core,c) for c in schedule],wave)
            emit("A_train",wave=wave,pairs=len(schedule),
                 ticks=int(core.chemistry.tick)-tick,updates=r["spiking_token_updates"],
                 dendritic=r["readout_token_updates"])
        a=free_panel(core,A,ids,"content_after_A")
        held_initial={c.key for c,r in zip(A,initial) if c.split=="heldout" and r["exact_eos"]}
        held_final={c.key for c,r in zip(A,a) if c.split=="heldout" and r["exact_eos"]}
        correct=sum(r["exact_eos"] for r in a)
        emit("A_gate",exact=correct,total=8,new_heldout=sorted(held_final-held_initial))
        require(correct==8 and bool(held_final-held_initial),"A acquisition gate failed; no B")
        again=free_panel(core,A,ids,"content_preB_repeat")
        require(a==again,"same-owner native raw A repeat differs; no B")
        ref=observe_train(core,A_train[0],ids)
        emit("fixed_pre_B_anchor",case=A_train[0].key,roles=public_rows(ref))
        pin=digest(core);snap=core.export_runtime_state()
        try:
            cap=capture_content(core,B_train[0])
            admit(core,cap,A_train[0],ids,ref)
        finally:
            core.load_runtime_state(snap,remove_missing_attributes=True)
            require(digest(core)==pin,"terminal pre-B owner restore mismatch")
            emit("pre_B_restore",exact=True,owner=pin)
        emit("summary",status="actual_content_writer_diagnostic_complete",
             complete_wave_efficacy_not_tested=True)
    finally:
        core.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    try:
        run(args.assets)
    except Abstain as exc:
        emit("summary",status="abstained",reason=str(exc),mode="content_diagnostic")
