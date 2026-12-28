"""Frontier 02.4 native localization and reject-only whole-wave admission.

A new disposable Flat, actual full ordered GPT-2 BPE vocabulary. Capture
quiescent boundaries without evaluating or restoring inside a stock wave;
evaluate the saved exact owners afterwards under fixed inference flags.
Private temporary before-images are deleted, never exported as artifacts.
The first crossing brackets a native interval, not a component's causal
effect. Same-origin official training-scope/recovery controls are separate.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import wraps
import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from tools.probes.frontier_causal_stability import (
    Cut, Observation, RoleLoss, RolePanel, Signal, admit_wave, drift,
    isolated_trial, localize,
)
from tools.probes.frontier_native_readout_trial import (
    ASSET_SHA, A_WAVES, A_PAIRS, SEED, MODULES, Flat, Abstain, hook,
    observe_train, old_panel, pair, train_wave, make_cases, check_vocab,
    digest, data_sha256, runtime_source_sha256, require, Case,
)
from tools.probes.native_full_vocab_retention import (
    free, observe_windows, verify_window_receipt, rank_metrics,
)
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit

SCOPE = "native_fixed_teacher_inference_flags"
CREDIT_SCOPE = "physical_training_receipt"
RUNTIME_SHA = "6dac19019ffd18de570809a18b61409f04dbf9e8f2e64d51bbcab8c42f206f99"
MAX_SNAPSHOTS = 24
MAX_DISK_BYTES = 8 * 1024**3
STAGES = (
    "pre_B", "registered_before_reward", "reward_exit", "query_exit",
    *(f"role{i}_{stage}" for i in range(2) for stage in (
        "context_ready_pre_physical", "physical_exit_pre_predict",
        "prediction_consumed_pre_learn", "sll_learn_exit", "credit_exit")),
    "readout_batch_entry",
    *(f"writer{i}_{stage}" for i in range(2) for stage in (
        "pre_bank", "bank_exit", "writer_exit")),
    "readout_batch_exit", "wave_exit",
)


def emit(stage, **fields):
    print("FRONTIER024 " + json.dumps({"stage": stage, **fields},
          sort_keys=True, allow_nan=False), flush=True)


def owner_flags(core):
    return bool(core.life.cfg.language_full_window), bool(core.life.training_active)


@contextmanager
def flags(core, requested):
    before = digest(core)
    original = owner_flags(core)
    core.life.cfg.language_full_window, core.life.training_active = requested
    try:
        yield
    finally:
        core.life.cfg.language_full_window, core.life.training_active = original
        if digest(core) != before:
            raise RuntimeError("FAIL CLOSED: read-mode experiment changed the owner")


def observation(case, rows, reference):
    panel, tolerances = old_panel(case, rows, reference, "native_verified_read")
    return Observation(tuple(Signal(x.key, float(x.value), float(t))
                              for x,t in zip(panel.rows,tolerances)), True, SCOPE)


def old_read(core, case, ids, reference, read_flags):
    try:
        with flags(core, read_flags):
            rows = observe_train(core, case, ids)
            ob = observation(case, rows, reference)
            # Only aggregate measurements; no physical vectors or state hashes.
            stats = []
            for row, ref in zip(rows, reference):
                stats.append(dict(role=row["role"], rank=row["rank"], margin=row["margin"],
                    nll=row["nll"], readout_l2=float((row["readout"]-ref["readout"]).norm()),
                    tdr_l2=float((row["tdr"]-ref["tdr"]).norm()),
                    mesh_l2=float((row["mesh"]-ref["mesh"]).norm())))
        return ob, stats
    except Abstain as exc:
        return Observation((), False, SCOPE, str(exc)), []


def new_read(core, case, ids, read_flags):
    """Native full-vocab role-specific teacher NLL; eventless is never zero."""
    targets = [case.target, core.eos_token_id]
    require(case.split == "train", "guard new read must be train-only")
    rows = []
    original = core._language_token_distribution

    @wraps(original)
    def distribution(*args, **kw):
        pos = args[2] if len(args) > 2 else kw["pos"]
        prefix = args[1] if len(args) > 1 else kw["prefix"]
        require(pos == len(rows) and pos < 2 and list(prefix) == targets[:pos],
                "new read identity mismatch")
        start = int(core.chemistry.tick)
        with observe_windows(core) as windows:
            tokens, logits, out, l5 = original(*args, **kw)
        end = int(core.chemistry.tick)
        frames, _ = verify_window_receipt(core,out,windows,start,end,0)
        require(tokens == list(ids) and frames, "new read physical vocabulary mismatch")
        loop = core.spiking_language_loop
        event = bool(loop.last_spike_nonzero)
        read = loop.decoder_input(loop.last_features)
        require(torch.allclose((read.to(loop.w_projector) @ loop.w_projector),
                               logits, atol=2e-6, rtol=2e-6),
                "new native Mesh parity mismatch")
        scored = rank_metrics(logits,tokens,targets[pos],eventful=event,eos=core.eos_token_id)
        rows.append(RoleLoss(pos,targets[pos],tuple(prefix),
                             float(scored["nll"]) if event else None,event))
        return tokens,logits,out,l5

    with flags(core, read_flags):
        with hook(core,"_language_token_distribution",distribution):
            report=core.teacher_forced_likelihood(case.prompt,case.color,use_tdr=True)
        require(report.get("available") is True and len(rows)==2,"new teacher read incomplete")
        content=report.get("token_rank_trace", [])
        stop=report.get("termination", {})
        require(len(content)==1 and content[0].get("gold_token_id")==targets[0]
                and stop.get("target_token")==targets[1]
                and content[0].get("mesh_event_available") is rows[0].eventful
                and stop.get("decision_available") is rows[1].eventful,
                "new native teacher role receipt mismatch")
    return RolePanel(case.key,tuple(rows),SCOPE)


def training_roles(case, eos, result):
    statuses=result.get("pair_training_statuses",[])
    receipts=statuses[0].get("token_credit_receipts",[]) if len(statuses)==1 else []
    # Missing training receipts must be visible and make admission fail.
    if (len(receipts)!=2 or not isinstance(statuses[0].get("pair_id"), str)
            or any(r.get("pair_id")!=statuses[0]["pair_id"] for r in receipts)):
        return RolePanel(case.key,(),CREDIT_SCOPE)
    if [r.get("target_token_id") for r in receipts] != [case.target, eos]:
        return RolePanel(case.key,(),CREDIT_SCOPE)
    roles=[]
    for r in receipts:
        event = r["mesh_event_available"] is True and r["loss_status"]=="scored"
        roles.append(RoleLoss(r["target_position"],r["target_token_id"],
                              tuple(r["prefix_ids"]),r["loss"] if event else None,event))
    return RolePanel(case.key,tuple(roles),CREDIT_SCOPE)


class Journal:
    """Bounded private snapshots of actual quiescent owners, not live eval."""
    def __init__(self, core, folder):
        self.core, self.folder = core, Path(folder)
        self.entries = {}
        self.total_bytes = 0

    def capture(self, name):
        if (name not in STAGES or name in self.entries or len(self.entries)>=MAX_SNAPSHOTS
                or (self.entries and STAGES.index(name)<=STAGES.index(next(reversed(self.entries))))):
            raise RuntimeError("unexpected native cut sequence: "+name)
        require_quiescent_prediction_credit(self.core.spiking_language_loop,"causal checkpoint")
        # Save only data produced by the native snapshot exporter. No state
        # files are uploaded. Fingerprint includes full numeric state and RNG.
        tick=int(self.core.chemistry.tick)
        mode=owner_flags(self.core)
        snapshot=self.core.export_runtime_state()
        fp=data_sha256(snapshot)
        path=self.folder/f"{len(self.entries):02d}.pt"
        torch.save(snapshot,path)
        del snapshot
        size=path.stat().st_size
        self.total_bytes+=size
        if self.total_bytes>MAX_DISK_BYTES:
            raise Abstain("private checkpoint disk budget exceeded")
        if digest(self.core)!=fp:
            raise RuntimeError("FAIL CLOSED: checkpoint capture changed owner: "+name)
        self.entries[name]=(path,fp,tick,mode)
        emit("captured",cut=name,tick=tick,training_active=mode[1],
             full_window=mode[0],snapshot_bytes=size)

    def evaluate(self, old, ids, reference, anchor, read_flags):
        cuts=[]
        last_tick=0
        for name in STAGES:
            if name not in self.entries:
                ob=Observation((),False,SCOPE,"native_boundary_not_reached")
                cuts.append(Cut(name,last_tick,ob,False))
                emit("cut",name=name,tick=None,verified=False,drift=asdict(drift(anchor,ob)),roles=[])
                continue
            path,fp,tick,mode=self.entries[name]
            snapshot=torch.load(path,map_location="cpu",weights_only=True)
            if data_sha256(snapshot)!=fp:
                raise RuntimeError("FAIL CLOSED: private checkpoint hash mismatch")
            self.core.load_runtime_state(snapshot,remove_missing_attributes=True)
            del snapshot
            if digest(self.core)!=fp or int(self.core.chemistry.tick)!=tick or owner_flags(self.core)!=mode:
                raise RuntimeError("FAIL CLOSED: native boundary restore mismatch: "+name)
            check_vocab(self.core,ids)
            ob,stats=old_read(self.core,old,ids,reference,read_flags)
            if digest(self.core)!=fp:
                raise RuntimeError("FAIL CLOSED: checkpoint read changed owner")
            cuts.append(Cut(name,tick,ob,True))
            emit("cut",name=name,tick=tick,verified=True,actual_mode=list(mode),
                 drift=asdict(drift(anchor,ob)),roles=stats)
            last_tick=tick
            path.unlink()
        return tuple(cuts)


def stock_with_cuts(core, case, journal):
    """Record actual native method boundaries; do not score or restore here."""
    loop, life, ro=core.spiking_language_loop,core.life,core.dendritic_plateau_readout
    counters={}
    def numbered(key):
        n=counters.get(key,0)
        counters[key]=n+1
        if n>1:
            raise RuntimeError("unexpected third native role: "+key)
        return n

    def method(obj,name,*,before=None,after=None,numbered_key=None):
        original=getattr(obj,name)

        @wraps(original)
        def wrapper(*args,**kw):
            number=numbered(numbered_key) if numbered_key is not None else None
            if before is not None:
                journal.capture(before if number is None else before.format(i=number))
            result=original(*args,**kw)
            if after is not None:
                journal.capture(after if number is None else after.format(i=number))
            return result
        return hook(obj,name,wrapper)

    with ExitStack() as stack:
        stack.enter_context(method(life,"training_reward",before="registered_before_reward",
                                   after="reward_exit"))
        stack.enter_context(method(core,"_prepare_language_query",after="query_exit"))
        stack.enter_context(method(core,"_present_language_window",
                                   before="role{i}_context_ready_pre_physical",numbered_key="window"))
        stack.enter_context(method(loop,"predict",before="role{i}_physical_exit_pre_predict",
                                   numbered_key="predict"))
        # _learn_token executes only after consumption of the external
        # prediction receipt by the public SLL.learn path.
        stack.enter_context(method(loop,"_learn_token",
            before="role{i}_prediction_consumed_pre_learn",after="role{i}_sll_learn_exit",
            numbered_key="learn"))
        stack.enter_context(method(life,"record_credit",after="role{i}_credit_exit",
                                   numbered_key="credit"))
        stack.enter_context(method(ro,"imprint_response_batch_vectorized",
                                   before="readout_batch_entry",after="readout_batch_exit"))
        stack.enter_context(method(ro,"_learn_bank",before="writer{i}_pre_bank",
                                   after="writer{i}_bank_exit",numbered_key="bank"))
        stack.enter_context(method(ro,"_learn_readout_token",after="writer{i}_writer_exit",
                                   numbered_key="writer"))
        result=train_wave(core,[pair(core,case)],4)
    journal.capture("wave_exit")
    return result


def free_panel_compact(core,cases,ids,stage):
    origin=digest(core)
    rows=[]
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            row=free(core,c,ids,cache,recovery=1,release=True,max_tokens=3)
            rows.append(row)
            emit("free",panel=stage,case=c.key,split=c.split,
                 exact=bool(row["exact_eos"]),eventless=row["eventless_decisions"],
                 physical_ticks=row["physical_ticks"],
                 decoded=core.decode_tokens(row["decision_ids"]))
    if digest(core)!=origin:
        raise RuntimeError("FAIL CLOSED: free panel changed owner")
    return rows


def ordinary_wave(core,case,*,recovery,modules):
    previous=core.life.cfg.language_full_window
    core.life.cfg.language_full_window=True
    try:
        return core.train_wave_with_neuromodulator_reward(
            [pair(core,case)],wave_idx=4,training_modules=modules,
            mesh_recovery_extra_windows=recovery)
    finally:
        core.life.cfg.language_full_window=previous


def evaluate_endpoint(core,old,new,ids,reference,anchor,read_flags,cases,name,result,tick):
    # This runs only after a complete stock wave, never with pending credit.
    credit=training_roles(new,core.eos_token_id,result)
    ob,stats=old_read(core,old,ids,reference,read_flags)
    post=new_read(core,new,ids,read_flags)
    free_rows=free_panel_compact(core,cases,ids,name)
    emit("endpoint",arm=name,ticks=int(core.chemistry.tick)-tick,
         old=asdict(drift(anchor,ob)),old_roles=stats,
         training_credit=asdict(credit),new_teacher=asdict(post),
         mesh_updates=result.get("spiking_token_updates"),
         dendritic_updates=result.get("readout_token_updates"),
         hippocampal_episodes=result.get("hippocampal_episodes_trained"),
         recovered_tokens=result.get("spiking_recovered_tokens"),
         recovery_windows=result.get("spiking_recovery_extra_windows"),
         exact_A=sum(r["exact_eos"] for c,r in zip(cases,free_rows) if c.family=="A"),
         exact_B=sum(r["exact_eos"] for c,r in zip(cases,free_rows) if c.family=="B"))
    return ob,post,credit


def run(assets):
    require(runtime_source_sha256()==RUNTIME_SHA,"runtime source differs from 02.3 qualification")
    for name,expected in ASSET_SHA.items():
        path=assets/"data"/"gpt2"/name
        require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==expected,
                "missing or wrong public tokenizer asset "+name)
    core=Flat(root=assets,workers=1,cpu_threads=1,seed=SEED,
              cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    try:
        ids=list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core,ids)
        cases=make_cases(core)
        A=[c for c in cases if c.family=="A"]
        A_train=[c for c in A if c.split=="train"]
        B_train=[c for c in cases if c.family=="B" and c.split=="train"]
        emit("start",seed=SEED,vocab=len(ids),runtime=RUNTIME_SHA,
             experiment="one_pair_localization_not_full_B",declared_cuts=list(STAGES),
             source="fresh_native",read_flags=list(owner_flags(core)))
        initial=free_panel_compact(core,A,ids,"initial_A")
        for wave in range(1,A_WAVES+1):
            schedule=[]
            for repetition in range(3):
                for j in range(2):
                    two=A_train[2*j:2*j+2]
                    reverse=((wave-1)*3+repetition+j)%2==1
                    schedule.extend(two[::-1] if reverse else two)
            require(len(schedule)==A_PAIRS,"fixed A schedule changed")
            tick=int(core.chemistry.tick)
            r=train_wave(core,[pair(core,c) for c in schedule],wave)
            emit("A_train",wave=wave,pairs=len(schedule),
                 ticks=int(core.chemistry.tick)-tick,
                 mesh_updates=r["spiking_token_updates"],dendritic_updates=r["readout_token_updates"])
        trained=free_panel_compact(core,A,ids,"after_A")
        held={c.key for c,r,i in zip(A,trained,initial)
              if c.split=="heldout" and r["exact_eos"] and not i["exact_eos"]}
        correct=sum(r["exact_eos"] for r in trained)
        emit("A_gate",exact=correct,total=8,new_heldout=sorted(held))
        require(correct==8 and bool(held),"A acquisition gate failed; no B")
        again=free_panel_compact(core,A,ids,"pre_B_repeat")
        require(trained==again,"same-owner raw A repeat differs; no B")
        old,new=A_train[0],B_train[0]
        read_flags=owner_flags(core)
        reference=observe_train(core,old,ids)
        anchor=observation(old,reference,reference)
        duplicate,_=old_read(core,old,ids,reference,read_flags)
        require(drift(anchor,duplicate).ratio==0,"fixed anchor repeat differs; no B")
        origin=digest(core)
        pre_new=new_read(core,new,ids,read_flags)
        emit("pre_B_new_teacher",roles=asdict(pre_new))
        # Deliberate flags-only diagnostic on the same origin. It is not a
        # normalized cut and is never admitted as evidence of a candidate.
        mode_control,mode_stats=old_read(core,old,ids,reference,(True,True))
        emit("flags_only_control",from_flags=list(read_flags),to_flags=[True,True],
             drift=asdict(drift(anchor,mode_control)),roles=mode_stats,
             exact_restore=digest(core)==origin)
        require(digest(core)==origin,"pre-B measurement changed owner")

        def trial(work):
            return isolated_trial(capture=core.export_runtime_state,
                fingerprint=lambda:digest(core),
                restore=lambda s:core.load_runtime_state(s,remove_missing_attributes=True),
                work=work)

        def stock():
            with tempfile.TemporaryDirectory(prefix="frontier024-private-") as folder:
                journal=Journal(core,folder)
                journal.capture("pre_B")
                tick=int(core.chemistry.tick)
                result=stock_with_cuts(core,new,journal)
                endpoint=evaluate_endpoint(core,old,new,ids,reference,anchor,read_flags,cases,
                                           "stock",result,tick)
                # All observations happen after the original live wave ended.
                cuts=journal.evaluate(old,ids,reference,anchor,read_flags)
                localization=localize(anchor,STAGES,cuts)
                emit("localization",**{k:v for k,v in asdict(localization).items() if k!="trace"},
                     captured=len(journal.entries),declared=len(STAGES),
                     private_snapshot_bytes=journal.total_bytes)
                # Last evaluated cut must be the same terminal anchor/flags.
                terminal=cuts[-1].observation
                if terminal!=endpoint[0]:
                    raise RuntimeError("FAIL CLOSED: terminal readback differed from exact duplicate")
                return endpoint

        arms=(("stock",stock),
              ("hippocampus_off",lambda: evaluate_control(core,old,new,ids,reference,anchor,
                    read_flags,cases,recovery=0,modules=("spiking","dendritic"),name="hippocampus_off")),
              ("recovery_1",lambda: evaluate_control(core,old,new,ids,reference,anchor,
                    read_flags,cases,recovery=1,modules=MODULES,name="recovery_1")))
        for name,work in arms:
            (endpoint,actual_origin)=trial(work)
            ob,post,credit=endpoint
            verdict=admit_wave(anchor,ob,pre_new=pre_new,post_new=post,credit=credit,
                    expected_origin=origin,actual_origin=actual_origin,restored=digest(core)==origin)
            emit("admission",arm=name,**asdict(verdict),owner_restored=True,
                 candidate_never_committed=True)
        if digest(core)!=origin:
            raise RuntimeError("FAIL CLOSED: terminal pre-B owner mismatch")
        emit("summary",status="actual_native_causal_diagnostic_complete",
             arms=3,pre_B_exact_restore=True,full_B_schedule=False,
             single_seed=True,matched_compute=False,raw_vectors_published=False)
    finally:
        core.close()


def fixture():
    """Controlled real physical seam, explicitly not language retention."""
    from nightlab_native_fixtures import owner
    core=owner(761)
    try:
        core.spiking_language_loop.learning_enabled=True
        core.learning_enabled=True
        core.life.learning_enabled=True
        ids=list(core.spiking_language_loop.token_ids)
        case=Case("seam-train-0","seam","train","fixture","alpha gives beta query agent",
                  core.encode_text("alpha")[0],"alpha","seam-train-0",-1,-1)
        train_wave(core,[pair(core,case)]*2,1)
        reference=observe_train(core,case,ids)
        anchor=observation(case,reference,reference)
        read_flags=owner_flags(core)
        def work():
            with tempfile.TemporaryDirectory(prefix="frontier024-fixture-") as folder:
                journal=Journal(core,folder)
                journal.capture("pre_B")
                result=stock_with_cuts(core,case,journal)
                cuts=journal.evaluate(case,ids,reference,anchor,read_flags)
                require(len(journal.entries)==len(STAGES),"fixture cut missing")
                require(all(x.snapshot_verified for x in cuts),"fixture checkpoint unverified")
                return localize(anchor,STAGES,cuts),training_roles(case,core.eos_token_id,result)
        (out,fp)=isolated_trial(capture=core.export_runtime_state,
            fingerprint=lambda:digest(core),
            restore=lambda s:core.load_runtime_state(s,remove_missing_attributes=True),work=work)
        result,credit=out
        emit("fixture_result",captured=len(STAGES),localization=result.status,
             credit=asdict(credit),exact_restore=digest(core)==fp,
             full_vocabulary=False,stand_in_codec=True)
    finally:
        core.close()


def evaluate_control(core,old,new,ids,reference,anchor,flags_,cases,*,recovery,modules,name):
    tick=int(core.chemistry.tick)
    result=ordinary_wave(core,new,recovery=recovery,modules=modules)
    return evaluate_endpoint(core,old,new,ids,reference,anchor,flags_,cases,name,result,tick)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--assets",type=Path)
    modes.add_argument("--fixture",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    try:
        if args.fixture:
            fixture()
        else:
            run(args.assets)
    except Abstain as exc:
        if args.fixture:
            raise
        emit("summary",status="abstained",reason=str(exc),raw_vectors_published=False)
