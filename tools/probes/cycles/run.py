"""Interleave lessons with complete nights on one continuous Flat owner."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
import time
from unittest.mock import patch

import numpy as np
import torch

from tools.probes.native_full_vocab_retention import LOCAL_ASSET_SHA, VOCAB_SIZE, check_vocab
from tools.probes.swr.priority import forgetting
from tools.probes.swr.replay import observe_bout, physiology
from tools.probes.swr.run import Snapshot, measure, owner, teach
from tools.probes.swr.transfer import confirmed
from tools.probes.wake.protection import observe_successes, protected_fit
from tools.probes.wake.run import advance, finish, provenance, record
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism_core import ZiwagoOrganism
from .adaptive import CONTROLS, SCHEDULE
from .waking import TEN, THREE, decide, stored_margins, verdict
from .restart import restore_night, save_night
from .memory import TraceBank, four_lessons, lessons, propose, reference, revised, shared_context


def source():
    return dict(provenance(True), cycles={
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("run.py", "memory.py", "adaptive.py", "restart.py", "waking.py")})


def wait_for_sleep(core):
    """Sample after ordinary wake blocks. No direct writes to chemistry."""
    states = []
    for _ in range(32):
        advance(core, 100)
        states.append(physiology(core))
        if states[-1]["ado"] >= .39:
            break
    return states


def monitor(runtime, questions, ids, name, emit):
    rows = {}

    def report(stage, **panel):
        rows.update(panel["rows"])
        emit(stage, **panel)

    successful = observe_successes(runtime, questions, ids, name, report)
    return rows, successful


def correct_early_stop(runtime, memory, new, acquired, emit):
    """Respond to premature first-token EOS using already collected training pairs."""
    c = runtime.core_organism
    entry = owner(runtime)
    if (runtime.evaluation_depth or not c.chemistry.is_awake
            or not c.learning_enabled or not c.life.learning_enabled):
        raise RuntimeError("expected an active waking lesson")
    banks, trace = memory.snapshot()
    covered = {q.target for q in new if q.key in banks[-1]}
    stop = [q.key for q in new if acquired[q.key]["decision_ids"] == [c.eos_token_id]]
    skip = ("no_early_stop" if not stop else
            "missing_target" if covered != {q.target for q in new} else None)
    fit = None
    if not skip:
        fit = protected_fit(c.spiking_language_loop, banks, [], {"cross": {}}, daytime=True)
    end = owner(runtime)
    if entry["tick"] != end["tick"] or entry["outer"] != end["outer"] or memory.snapshot()[1] != trace:
        raise RuntimeError("waking correction changed clock, outer state or memory")
    emit("day", name="day", stop=stop, skip=skip, before=entry, end=end, trace=trace, fit=fit)


@torch.no_grad()
def protect_lesson(runtime, memory, new, acquired, observed, prior, after, emit, *, control=False):
    """Decide on a private decoder, before observing any other free training answers."""
    c = runtime.core_organism
    loop = c.spiking_language_loop
    if (runtime.evaluation_depth or not c.chemistry.is_awake
            or not c.learning_enabled or not c.life.learning_enabled):
        raise RuntimeError("expected an active waking lesson")
    banks, trace = memory.snapshot()
    entry = owner(runtime)
    stop = [q.key for q in new if acquired[q.key]["decision_ids"] == [c.eos_token_id]]
    signal = decide(prior, after, stop, [q.target for q in new],
                    [q.target for q in new if q.key in observed])
    skip = signal["skip"]
    # A missing complete pair for a stopping prompt cannot be repaired using
    # its own onset. Other complete examples of the same target may still help.
    supported = [k for k in stop if k in observed]
    fit = fork = None
    if not skip:
        shadow = copy(loop)
        shadow.w_projector = loop.w_projector.clone()
        fit = protected_fit(shadow, banks, [], {"cross": {}}, daytime=True)
        skip = verdict(fit, signal["degraded"], supported)
        if owner(runtime) != entry or memory.snapshot()[1] != trace:
            raise RuntimeError("preview changed owner or memory")
        if not skip:
            if control and signal["degraded"] and not stop:
                fork = Snapshot(runtime)
            # Copy only the proposed columns. Keep the live projector identity.
            w = loop.w_projector
            cols = fit["proposal"]["columns"]
            saved = w[:, cols]
            try:
                w[:, cols] = shadow.w_projector[:, cols]
                if not torch.equal(w, shadow.w_projector) or data_sha256(w) != fit["after"]:
                    raise RuntimeError("waking install differed from preview")
            except BaseException:
                w[:, cols] = saved
                raise
    end = owner(runtime)
    if (entry["tick"] != end["tick"] or entry["outer"] != end["outer"]
            or memory.snapshot()[1] != trace or (skip and end != entry)):
        raise RuntimeError("invalid waking transition")
    emit("day", name="day", stop=stop, signal=signal, skip=skip, before=entry,
         end=end, trace=trace, fit=fit, control=fork is not None)
    return fork


def contrast_waking(runtime, fork, samples, seen, ids, emit):
    """Compare an untreated copy only after the guarded decision and rest."""
    protected = Snapshot(runtime)
    try:
        fork.restore()
        control = wait_for_sleep(runtime.core_organism)
        if control != samples:
            raise RuntimeError("unmatched waking physiology")
        emit("wake_control", fork=fork.entry, protected=protected.entry,
             end=owner(runtime), samples=control)
        measure(runtime, seen, ids, "untreated", emit)
    finally:
        protected.restore()


def recovery_mode(atp, threshold):
    """Read the existing wake threshold without changing physiology."""
    if not 0 <= atp <= 1 or not 0 < threshold <= 1:
        raise ValueError("invalid ATP observation or wake threshold")
    return "attenuate" if atp < threshold else "phase"


def reduce_excitation(ctx, mode):
    """Scale transient receptors on ordinary sleep ticks only, never on a replay."""
    if mode not in ("phase", "attenuate", "inhibit"):
        raise ValueError("unrecognized recovery policy")
    if mode == "phase" or not ctx["is_sleep_tick"] or ctx["scco_rate_scale"] == 1.:
        return ctx
    gains = tuple((.25*a, .25*b) for a, b in ctx["scco_sleep_gains"])
    out = dict(ctx, scco_rate_scale=.25*ctx["scco_rate_scale"], scco_sleep_gains=gains)
    if mode == "inhibit":
        out["vth_shift"] = ctx.get("vth_shift", 0.)-6.
    return out


@contextmanager
def recovery(core, mode):
    """Observe actual ticks including unmodified replay and final waking step."""
    stats = dict(mode=mode, changed=0, bypass=0, observations=[])
    original = core.moe_cortex.step

    def step(*args, **kwargs):
        ctx = kwargs["organism_context"]
        kwargs["organism_context"] = reduce_excitation(ctx, mode)
        stats["bypass" if kwargs["organism_context"] is ctx else "changed"] += 1
        if (stats["changed"] + stats["bypass"]) % 200 == 0:
            stats["observations"].append(physiology(core))
        return original(*args, **kwargs)

    with patch.object(core.moe_cortex, "step", step):
        yield stats


def night(runtime, train, seen, ids, risks, memory, final, emit, *, cycle=None):
    c = runtime.core_organism
    banks, trace = memory.snapshot()
    entry = owner(runtime)
    hip = getattr(c.life.hippo, "episodic", c.life.hippo)
    emit("entry", risks=risks, state=physiology(c), owner=entry, trace=trace,
         epochs=list(hip.episode_epochs), interleaved_replays=hip.interleaved_replays)
    prefix = int(c.chemistry.physiology_cfg.nrem_min_ms)-1
    adaptive = cycle is not None
    with observe_bout(runtime, train, risks, True) as obs:
        window = runtime.sleep_cycle(requested=True, max_ticks=500)
        first = physiology(c)
        if first["tick"] != entry["tick"]+500 or first["phase"] != "nrem":
            raise RuntimeError("unmatched physical window")
        if adaptive:
            # Keep observing the physical gate if the SWR arrives late.
            with patch.object(c, "scco_metabolic_mode", "phase", create=True):
                window = runtime.sleep_cycle(requested=False, max_ticks=prefix-500)
    emit("window", gate=window["hippocampus_swr_gate"], write=window["hippocampus_swr_cortical_write"],
         observation=obs, state=first)
    replay = confirmed(obs)
    if len(set(replay)) != len(replay):
        raise RuntimeError("duplicate replay")
    if not adaptive:
        with patch.object(c, "scco_metabolic_mode", "phase", create=True):
            runtime.sleep_cycle(requested=False, max_ticks=prefix-500)
    fork = Snapshot(runtime)
    if c.chemistry.phase != "nrem" or fork.entry["tick"] != entry["tick"]+prefix:
        raise RuntimeError("invalid NREM fork")
    absent = [q.key for q in train if q.key not in banks[-1]]
    skip = ("incomplete_swr" if len(replay) != 4 else
            "missing_training_trace" if absent else None)
    state = physiology(c)
    threshold = c.chemistry.physiology_cfg.atp_wake_threshold
    regulation = recovery_mode(state["atp"], threshold)
    emit("fork", owner=fork.entry, replay=replay, missing=absent, skip=skip,
         state=state, threshold=threshold, recovery=regulation,
         regulation="phase", from_tick=entry["tick"]+500)
    reference = None
    limit = c.life.cfg.max_sleep_ticks-prefix
    modes = ["native", "recent", "history"] if final else ["native", "history"]
    decision = None
    revised_memory = memory
    if adaptive:
        modes = ["history", "recent", "adaptive"] if cycle in CONTROLS else ["adaptive"]
        if not skip:
            decision = propose(c.spiking_language_loop, memory, replay)
            emit("decision", **decision)
            revised_memory = revised(memory, decision["plans"][decision["selected"]])
            if owner(runtime) != fork.entry:
                raise RuntimeError("decision mutated the common fork")
    for mode in modes:
        # Only the last continuation lives into the next lesson.
        if reference is not None:
            fork.restore()
        samples = [{}, {}, banks[-1]] if mode == "recent" else banks
        if mode == "adaptive":
            samples = revised_memory.snapshot()[0]
        intervention = mode != "native" and not skip
        # Retry only an incomplete physical control, from the exact same
        # fork and before any response or fitted continuation is observed.
        while True:
            try:
                with recovery(c, regulation) as stats:
                    change, sleep = finish(runtime, "guard" if intervention else "native",
                                           samples, replay, limit, {"cross": {}} if intervention else None)
                break
            except RuntimeError as exc:
                eligible = (adaptive and reference is None and regulation != "inhibit"
                            or mode == "native" and regulation == "attenuate")
                retry = (eligible and str(exc) in ("missing REM boundary", "incomplete sleep bout")
                         and not c.chemistry.is_awake and c.chemistry.tick == entry["tick"]+4096)
                emit("retry" if retry else "failure", name=mode, reason=str(exc), state=physiology(c),
                     events=c.chemistry.phase_events[-3:], recovery=stats)
                if not retry:
                    raise
                fork.restore()
                regulation = "attenuate" if regulation == "phase" else "inhibit"
        sleep["recovery"] = stats
        if reference is None:
            reference = sleep
        if sleep != reference or sleep["write"] != window["hippocampus_swr_cortical_write"]:
            raise RuntimeError("unmatched SWR or sleep trajectory")
        if decision is not None:
            expected = decision["selected"] if mode == "adaptive" else mode
            if change["fit"] != decision["fits"][expected]:
                raise RuntimeError("physical fit differs from training-only preview")
        end = owner(runtime)
        emit("wake", name=mode, fork=fork.entry, change=change, sleep=sleep, end=end)
        if mode != modes[-1]:
            measure(runtime, seen, ids, mode, emit)
    if data_sha256(banks) != trace["digest"] or memory.snapshot()[1] != trace:
        raise RuntimeError("an intervention changed the evidence bank")
    if decision is not None and not change["fit"]["skip"]:
        memory.items = revised_memory.items
    return end


def run_header(args, initial, cases, pin):
    policy = args.wake_policy
    guarding = policy == "adaptive"
    adaptive = args.order == SCHEDULE
    if guarding:
        schema = TEN if adaptive else THREE
    elif adaptive:
        schema = "flat.reconsolidation.v1" if policy == "early-stop" else "flat.reconsolidation.off.v1"
    else:
        schema = "flat.cycles.day.v3" if policy == "early-stop" else "flat.cycles.v3"
    header = dict(schema=schema, owner=initial, order=args.order,
                  seed=args.seed, torch=str(torch.__version__), assets=LOCAL_ASSET_SHA,
                  source=pin, cases=[asdict(q) for q in cases])
    if guarding:
        header["compare_wake"] = args.compare_wake
    return header


def run(runtime, args, pin, emit, *, resume=None):
    core = runtime.core_organism
    ids = list(range(VOCAB_SIZE))
    core.spiking_language_loop.ensure_tokens(ids)
    check_vocab(core, ids)
    if core.eos_token_id != 50256 or set(core._id_to_token_raw) != set(ids):
        raise RuntimeError("expected public BPE vocabulary")
    adaptive = args.order == SCHEDULE
    policy = args.wake_policy
    guarding = policy == "adaptive"
    if policy not in ("adaptive", "early-stop", "off") or (args.compare_wake and not guarding):
        raise ValueError("invalid waking policy")
    cases = four_lessons(core) if adaptive else lessons(core)
    initial = Snapshot(runtime)
    header = run_header(args, initial.entry, cases, pin)
    memory, past = TraceBank(), {}
    seen, train, shared = [], [], []
    previous, completed = initial.entry, 0
    if resume:
        completed, past, previous = resume(header, runtime, memory)
    else:
        emit("start", **header)
    for i, family in enumerate(args.order):
        fresh = [q for q in cases if q.family == family]
        new = [q for q in fresh if q.split == "train"]
        novel = family not in args.order[:i]
        if novel:
            seen.extend(fresh)
            train.extend(new)
        hold = [q for q in seen if q.split == "heldout"]
        aug = shared_context(train[:4], new) if novel else []
        shared.extend(aug)
        if len({tuple(core.encode_text(q.prompt)) for q in shared+cases}) != len(shared)+len(cases):
            raise RuntimeError("contaminated shared context")
        if i < completed:
            continue
        if owner(runtime) != previous:
            raise RuntimeError("lesson did not inherit the previous wake")
        emit("lesson", family=family, entry=previous, shared=[asdict(q) for q in aug])
        if novel:
            measure(runtime, fresh, ids, "baseline", emit)
        if guarding:
            older = [q for q in train if q.family != family]
            prior = stored_margins(core.spiking_language_loop, memory, older, previous["tick"])
        teach(core, new, family, i*3, emit)
        if guarding:
            rescored = stored_margins(core.spiking_language_loop, memory, older, previous["tick"])
        acquired, correct = monitor(runtime, new, ids, "acquired", emit)
        errors = [q for q in new if q.key not in correct]
        if errors:
            correct.update(record(runtime, errors, ids, emit, acquired))
        memory.add(new, correct, int(core.chemistry.tick))
        fork = None
        if guarding:
            fork = protect_lesson(runtime, memory, new, acquired, correct, prior, rescored, emit,
                                  control=args.compare_wake)
        elif policy == "early-stop":
            correct_early_stop(runtime, memory, new, acquired, emit)
        for q in new:
            past[q.key] = (acquired[q.key] if novel else
                           reference([past[q.key], acquired[q.key]], core.eos_token_id))
        rest = wait_for_sleep(core)
        emit("rest", samples=rest)
        compared = fork is not None
        if compared:
            contrast_waking(runtime, fork, rest, seen, ids, emit)
            del fork
        before, correct = monitor(runtime, train, ids, "pre", emit)
        if not adaptive or i+1 in CONTROLS or compared:
            measure(runtime, hold, ids, "pre_hold", emit)
        risks = {q.key: forgetting([past[q.key]], before[q.key], core.eos_token_id) for q in train}
        # Only training errors / ties need a teacher path. Shared cues are
        # labelled once when a family arrives and never enter the SWR ledger.
        refresh = [q for q in train if q.key not in correct] + aug

        def checked(stage, **data):
            for key, rec in data["records"].items():
                if key in before:
                    onset = before[key]["full_rank"][0]
                    if any(onset[k] != rec["positions"][0][k]
                           for k in ("feature_sha256", "eventful", "target")):
                        raise RuntimeError("unmatched teacher onset")
            emit(stage, **data)

        captured = record(runtime, refresh, ids, checked)
        memory.add(train+aug, {**correct, **captured}, int(core.chemistry.tick))
        previous = night(runtime, train, seen, ids, risks, memory, i == 2, emit,
                         cycle=i+1 if adaptive else None)
        name = "adaptive" if adaptive else "history"
        awake, correct = monitor(runtime, train, ids, name, emit)
        measure(runtime, hold, ids, name+"_hold", emit)
        memory.add(train, correct, previous["tick"])
        for q in train:
            past[q.key] = reference([past[q.key], before[q.key], awake[q.key]], core.eos_token_id)
        emit("carry", owner=owner(runtime), trace=memory.snapshot()[1])
        if getattr(args, "save_nights", None):
            save_night(args.save_nights, i+1, runtime, memory, past, args.out.read_text(encoding="utf-8"))
    advance(core, 600)
    emit("delay", owner=owner(runtime), state=physiology(core))
    measure(runtime, seen, ids, "late", emit)
    if source() != pin:
        raise RuntimeError("source changed")
    initial.restore()
    emit("complete", source=pin, restored=owner(runtime))


def add_wake_options(parser):
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--wake-policy", choices=["adaptive", "early-stop", "off"],
                        default="adaptive", help="waking protection, default adaptive")
    policy.add_argument("--day", dest="wake_policy", action="store_const", const="adaptive",
                        help="compatibility alias for the default waking protection")
    parser.add_argument("--compare-wake", action="store_true",
                        help="also measure an untreated fork for isolated interference repairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--order", choices=[SCHEDULE]+["".join(p) for p in permutations("ABC")], required=True)
    parser.add_argument("--seed", type=int, default=1877)
    add_wake_options(parser)
    parser.add_argument("--save-nights", type=Path, help="new private directory for per-night snapshots")
    parser.add_argument("--resume", type=Path, help="trusted local night snapshot from this build")
    args = parser.parse_args()
    if args.compare_wake and args.wake_policy != "adaptive":
        parser.error("--compare-wake requires adaptive waking protection")
    if not 0 <= args.seed < 2**32:
        parser.error("invalid seed")
    for name, digest in LOCAL_ASSET_SHA.items():
        if hashlib.sha256((args.assets/"data/gpt2"/name).read_bytes()).hexdigest() != digest:
            parser.error("unexpected tokenizer assets")
    if args.save_nights:
        args.save_nights.mkdir(mode=0o700, exist_ok=False)
    pin = source()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    start = time.monotonic()
    with args.out.open("x", encoding="utf-8") as out:
        def resume(header, runtime, memory):
            nonlocal start
            completed, past, carry = restore_night(args.resume, header, runtime, memory, out)
            start = time.monotonic()-carry["seconds"]
            return completed, past, carry["owner"]

        def emit(stage, **data):
            print(json.dumps(dict(stage=stage, seconds=time.monotonic()-start, **data),
                             allow_nan=False, separators=(",", ":")), file=out, flush=True)

        with ZiwagoOrganism(root=args.assets, workers=1, cpu_threads=1, seed=args.seed,
                            auto_load_checkpoint=False, cortical_shape=(4, 256),
                            speech_representation="coincidence") as runtime:
            run(runtime, args, pin, emit, resume=resume if args.resume else None)


if __name__ == "__main__":
    main()
