#!/usr/bin/env python3
"""Independent native training readback probe; no default runtime changes.

One fresh 4×256 CPU owner per telemetry setting, actual GPT-2 BPE vocabulary.
Benchmark stock/discard/quiet/stock on the same restored owner. Separately
observe actual physical present frames, raw logits and local return sites
under short CPU-only profiler ranges. No GPU measurements or skill claims.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import fields, is_dataclass
from functools import wraps
import gc
import hashlib
import json
from pathlib import Path
import math
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, VOCAB_SIZE, panel, source_identity, verify_source_identity,
    check_vocab, generation,
)
from tools.probes.private_synout_readback import (
    compile_readback_clone, private_readback_scope, return_site_trace,
)
from ziwago.app.data import TokenizedDialogPair
from ziwago.cortex import column as cm
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256


def probe_identity():
    return {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("private_synout_readback.py","native_synout_readback_probe.py")}


def digest(core):
    return data_sha256(core.export_runtime_state(reuse_tensors=True, versions={}))


def version_snapshot(core):
    rows={}
    for i,col in enumerate(core.moe_cortex.columns):
        for name in ("w_ff","w_fb","w_rec"):
            syn=getattr(col,name)
            for key,v in vars(syn).items():
                if isinstance(v,torch.Tensor):
                    try: version=int(v._version)
                    except RuntimeError: version=None
                    rows[f"{i}.{name}.{key}"]=(v,version)
    return rows


def version_changes(before, after):
    result={}
    for key in sorted(set(before)|set(after)):
        if key not in before:
            # Some legitimate native telemetry fields start as Python scalars
            # and become represented tensors on first teaching. Keep additions
            # and removals explicit instead of assuming constant inventory.
            result[key]=["added",after[key][1]]
        elif key not in after:
            result[key]=["removed",None]
        else:
            identity,version=before[key]
            new_identity,new_version=after[key]
            same=identity is new_identity
            result[key]=[same, (new_version-version if same and version is not None
                                and new_version is not None else None)]
    return result


def semantic_report(report):
    # Only the two documented training wall-time/throughput fields are
    # excluded from semantic parity. Keep all other actual receipts.
    return {k:v for k,v in report.items() if k not in ("elapsed_sec","throughput_tok_per_sec")}


def plain(value):
    # Hash actual dataclass fields without deepcopying their tensors.
    if is_dataclass(value):
        return {f.name:plain(getattr(value,f.name)) for f in fields(value)}
    if isinstance(value,dict):
        return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return type(value)(plain(v) for v in value)
    return value


@contextmanager
def observe_native(core, ids):
    """Observe actual present receipts and decoder scores without alteration."""
    windows, tokens, physical = [], [], []
    def bind(obj,name,wrapper):
        had=name in vars(obj)
        prior=vars(obj).get(name)
        original=getattr(obj,name)
        setattr(obj,name,wrapper(original))
        def restore():
            if had: setattr(obj,name,prior)
            else: delattr(obj,name)
        return restore

    def tick_wrapper(original):
        @wraps(original)
        def observer(*args,**kwargs):
            start=int(core.chemistry.tick)
            out=original(*args,**kwargs)
            end=int(core.chemistry.tick)
            frames=tuple(getattr(out,"zone_event_frames",()))
            if end!=start+1 or len(frames)!=1 or frames[0].tick_id!=end:
                raise RuntimeError("actual integrated tick frame/clock mismatch")
            frame=frames[0]
            mask=core.spiking_language_loop._final_zonal_source_mask(frame)
            physical.append({"tick":end,"sha":data_sha256(plain(frame)),
                             "observed_zonal_event":bool(mask.any()) if isinstance(mask,torch.Tensor) else None,
                             "active_zone_ids":list(frame.active_zone_ids)})
            return out
        return observer

    def present_wrapper(original):
        @wraps(original)
        def observer(*args,**kwargs):
            start=int(core.chemistry.tick)
            out=original(*args,**kwargs)
            end=int(core.chemistry.tick)
            frames=tuple(getattr(out,"zone_event_frames",()))
            actual=[f.tick_id for f in frames]
            # Physical ID evidence, no guessed frames or inferred eligibility.
            if not frames or actual!=list(range(start+1,end+1)):
                raise RuntimeError("present physical frame coverage mismatch")
            row=[]
            for f in frames:
                row.append({"tick":f.tick_id,"sha":data_sha256(plain(f)),
                            "observed_zonal_event":bool(
                                core.spiking_language_loop._final_zonal_source_mask(f).any()),
                            "active_zone_ids":list(f.active_zone_ids)})
            windows.append({"tick_before":start,"tick_after":end,"frames":row})
            return out
        return observer

    def token_wrapper(original):
        @wraps(original)
        def observer(*args,**kwargs):
            comp,out,l5,ordered=original(*args,**kwargs)
            if tuple(ordered)!=tuple(ids):
                raise RuntimeError("not actual complete ordered BPE vocabulary")
            scores=comp.get("spiking",comp.get("mesh_decoder"))
            if not isinstance(scores,torch.Tensor) or scores.numel()!=len(ids):
                raise RuntimeError("raw native score inventory mismatch")
            pos=int(args[2] if len(args)>2 else kwargs["pos"])
            prefix=list(args[1] if len(args)>1 else kwargs["prefix"])
            loop=core.spiking_language_loop
            event=loop.last_spike_nonzero
            if type(event) is not bool:
                raise RuntimeError("missing native decoder availability")
            tokens.append({"position":pos,"prefix":prefix,"score_sha":data_sha256(scores),
                           "read_sha":data_sha256(loop.decoder_input(loop.last_features)),
                           "vocabulary_count":len(ordered),"eventful":event,
                           "frame_ticks":[f.tick_id for f in out.zone_event_frames]})
            return comp,out,l5,ordered
        return observer
    cleanup=[]
    try:
        cleanup.append(bind(core.life,"tick",tick_wrapper))
        cleanup.append(bind(core.life,"present",present_wrapper))
        cleanup.append(bind(core,"_language_token_components",token_wrapper))
        yield windows,tokens,physical
    finally:
        for restore in reversed(cleanup):restore()


@contextmanager
def profiler_range():
    """Only for the separate CPU profile, not the unprofiled wall clock."""
    original=cm._column_learn
    @wraps(original)
    def ranged(*args,**kwargs):
        with torch.profiler.record_function("LaneColumnLearn"):
            return original(*args,**kwargs)
    cm._column_learn=ranged
    try:yield
    finally:cm._column_learn=original


def profile_counts(prof):
    wanted={"aten::mean","aten::abs","aten::max","aten::item","aten::_local_scalar_dense",
            "aten::zeros_like"}
    counts={name:0 for name in sorted(wanted)}
    all_counts=dict(counts)
    ranges=0
    for event in prof.events():
        if event.name=="LaneColumnLearn":
            ranges+=1
        if event.name not in wanted:continue
        all_counts[event.name]+=1
        parent=event.cpu_parent
        while parent is not None and parent.name!="LaneColumnLearn":
            parent=parent.cpu_parent
        if parent is not None:counts[event.name]+=1
    return {"actual_cpu_operator_calls_in_column_ranges":counts,
            "actual_cpu_operator_calls_entire_profile":all_counts,
            "column_ranges":ranges, "cpu_only":True}


def run(args,emit):
    start=time.monotonic()
    source=source_identity()
    identity=probe_identity()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    assets={name:hashlib.sha256((args.assets/"data/gpt2"/name).read_bytes()).hexdigest()
            for name in LOCAL_ASSET_SHA}
    if assets!=LOCAL_ASSET_SHA:raise ValueError("public BPE asset pin mismatch")
    core=ZiwagoPureSynapticDialogueOrganismV14(
        root=args.assets, workers=1, cpu_threads=1, seed=args.seed,
        cortical_shape=(4,256), speech_representation="coincidence",
        collect_telemetry=args.telemetry,
    )
    anchor=None
    try:
        cases,_=panel(core,size="tiny")
        selected=[c for c in cases if c.family=="A" and c.split=="train"]
        ids=tuple(range(VOCAB_SIZE))
        if set(core._id_to_token_raw)!=set(ids):raise RuntimeError("not complete BPE")
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core,ids)
        if not core.learning_enabled or not core.spiking_language_loop.learning_enabled:
            raise RuntimeError("fresh owner must allow actual native learning")
        anchor=core.export_runtime_state()
        anchor_sha=data_sha256(anchor)
        if digest(core)!=anchor_sha:raise RuntimeError("anchor differs from actual owner")
        clone={"discard":compile_readback_clone("discard"),"quiet":compile_readback_clone("quiet")}
        emit(dict(stage="start",source=source,source_files=identity,assets=assets,
                  seed=args.seed,shape=[4,256],telemetry=args.telemetry,
                  torch=str(torch.__version__),vocabulary_count=len(ids),
                  vocabulary_sha=data_sha256(list(ids)),anchor_sha=anchor_sha,
                  actual_column_telemetry=[bool(c.collect_telemetry) for c in core.moe_cortex.columns],
                  training_cases=[c.key for c in selected],release_permitted=False))
        def restore():
            core.load_runtime_state(anchor,remove_missing_attributes=True)
            if digest(core)!=anchor_sha or data_sha256(anchor)!=anchor_sha:
                raise RuntimeError("exact original owner/RNG restore failed")
            check_vocab(core,ids)
        def budget():
            if time.monotonic()-start>args.max_seconds:
                raise TimeoutError("bounded readback trial budget reached")
        def pairs(chosen):
            return [TokenizedDialogPair("native_readback_fixture",core.encode_text(c.prompt),
                                        [c.target],quality_reward_hint=1.) for c in chosen]
        def arm(mode, chosen, proof=False):
            budget()
            restore()
            gc.collect()
            before_versions=version_snapshot(core) if proof else None
            tick0=int(core.chemistry.tick)
            with private_readback_scope(mode,clone["quiet" if mode=="quiet" else "discard"]) as (stats,fn,dispatch):
                with ExitStack() as stack:
                    if proof:
                        trace=stack.enter_context(return_site_trace(fn,dispatch,mode))
                        windows,tokens,physical=stack.enter_context(observe_native(core,ids))
                        prof=stack.enter_context(torch.profiler.profile(
                            activities=[torch.profiler.ProfilerActivity.CPU],
                            record_shapes=False, profile_memory=False, with_stack=False))
                        stack.enter_context(profiler_range())
                    t0=time.perf_counter()
                    report=core.train_wave_with_neuromodulator_reward(
                        pairs(chosen),wave_idx=1,training_modules=["spiking"])
                    elapsed=time.perf_counter()-t0
            tick1=int(core.chemistry.tick)
            check_vocab(core,ids)
            post=digest(core)
            versions=version_changes(before_versions,version_snapshot(core)) if proof else None
            del before_versions
            sem=semantic_report(report)
            outcome=dict(stage="proof" if proof else "timed",mode=mode,
                         owner_before_sha=anchor_sha,owner_after_sha=post,
                         report_sha=data_sha256(sem),report=sem,
                         native_ticks=tick1-tick0,version_changes_sha=data_sha256(versions),
                         # Return-site counters are measured in proof only.
                         dispatch=stats,unprofiled_wall_s=None if proof else elapsed,
                         profiled_wall_s=elapsed if proof else None,
                         spiking_token_updates=report["spiking_token_updates"],
                         actual_credit_receipts=[r for p in report["pair_training_statuses"]
                                                 for r in p["token_credit_receipts"]])
            if proof:
                if not windows or not tokens or not trace["column_wrapper_calls"]:
                    raise RuntimeError("actual native learning/physical seam not reached")
                if [row["tick"] for row in physical]!=list(range(tick0+1,tick1+1)):
                    raise RuntimeError("not complete actual integrated physical tick coverage")
                returns=sum(sum(trace[k].values()) for k in ("column_public_synout_returns","column_discard_returns","column_quiet_returns"))
                if returns!=trace["column_wrapper_calls"]:
                    raise RuntimeError("return-site count does not equal actual column calls")
                prof_counts=profile_counts(prof)
                if prof_counts["column_ranges"]!=trace["column_wrapper_calls"]:
                    raise RuntimeError("actual profiler range count disagrees with return trace")
                outcome.update(trace=trace,profile=prof_counts,
                               physical_windows=windows,token_reads=tokens,all_physical_ticks=physical,
                               physical_sha=data_sha256({"windows":windows,"ticks":physical}),
                               token_read_sha=data_sha256(tokens),
                               version_changes=versions)
                # Independent real free generation after the training. Read-
                # only strict context must restore the exact trained state.
                with core.evaluation_context(strict_content=True):
                    free=generation(core,selected[0].prompt,recovery=1,release=True,max_tokens=2)
                if digest(core)!=post:
                    raise RuntimeError("read-only post-training evaluation changed owner")
                free={k:v for k,v in free.items() if k!="latency_ms"}
                outcome.update(free_sha=data_sha256(free),free=free)
            restore()
            outcome["exact_restore"]=True
            emit(outcome)
            return outcome

        timed=[]
        order=("stock","quiet","discard","stock") if args.telemetry else (
            "stock","discard","quiet","stock")
        if not args.proof_only:
            for mode in order:
                timed.append(arm(mode,selected))
        proof=[arm(mode,selected[:1],True) for mode in ("stock","discard","quiet")]
        compare_fields=("owner_after_sha","report_sha","native_ticks")
        proof_fields=(*compare_fields,"version_changes_sha","physical_sha","token_read_sha","free_sha")
        timed_match=[all(x[k]==timed[0][k] for k in compare_fields) for x in timed]
        proof_match=[all(x[k]==proof[0][k] for k in proof_fields) for x in proof]
        if probe_identity()!=identity:raise RuntimeError("probe source changed")
        verify_source_identity(source,source_identity())
        emit(dict(stage="terminal",status="complete" if all(timed_match+proof_match) else "parity_failed",
                  timed_order=[] if args.proof_only else list(order),timed_matches=timed_match,proof_matches=proof_match,timed_omitted=args.proof_only,
                  actual_learning=all(x["spiking_token_updates"]>0 for x in timed+proof),
                  same_owner_exact_restore=digest(core)==anchor_sha,
                  seconds=time.monotonic()-start,release_permitted=False))
    finally:
        core.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=71)
    p.add_argument("--telemetry",action="store_true")
    p.add_argument("--proof-only",action="store_true",help="separate short native proof, omit timed bracket")
    p.add_argument("--max-seconds",type=float,default=240.)
    args=p.parse_args(argv)
    if not 0<=args.seed<2**32 or not math.isfinite(args.max_seconds) or not 0<args.max_seconds<=600:
        p.error("invalid bounded research settings")
    with args.output.open("x",encoding="utf-8") as handle:
        def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=handle,flush=True)
        try:run(args,emit)
        except Exception as exc:
            emit(dict(stage="terminal_error",error=str(exc),type=type(exc).__name__,release_permitted=False))
            raise
    return 0


if __name__=="__main__":raise SystemExit(main())
