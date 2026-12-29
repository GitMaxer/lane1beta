"""Consolidate in a real NREM to REM transition, then measure twice without fitting."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import time
from unittest.mock import patch

import numpy as np
import torch

from tools.probes.native_full_vocab_retention import (
    ExternalEvaluationBackupCache, LOCAL_ASSET_SHA, VOCAB_SIZE, capture, check_vocab, training_arrays,
)
from tools.probes.swr.priority import forgetting
from tools.probes.swr.replay import observe_bout, physiology
from tools.probes.swr.run import Snapshot, curriculum, measure, owner, source, summary, teach
from tools.probes.swr.transfer import confirmed
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism_core import ZiwagoOrganism
from .consolidate import consolidate


def provenance(conflict=False):
    files = ("run.py", "consolidate.py") + (("protection.py",) if conflict else ())
    return dict(source(), wake={
        f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
        for f in files})


def drift(loop, baseline, raw):
    """Include the cost of changing the decoder between the two observations."""
    read = loop.decoder_input(raw)
    return dict(raw=float((raw-baseline).norm()),
                deployed=float((read-baseline).norm()),
                projected=float((read-loop.decoder_input(baseline)).norm()),
                before_norm=float(baseline.norm()), after_norm=float(read.norm()))


def evaluate(runtime, cases, ids, name, emit, reference=None):
    core = runtime.core_organism
    loop = core.spiking_language_loop
    original = core._language_token_distribution
    pending, readings = [], {}

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        if (args[2] if len(args) > 2 else kwargs["pos"]) == 0:
            pending.append((loop.last_spike_nonzero, loop.last_features.detach().clone()))
        return result

    def report(stage, **data):
        if len(pending) != len(cases):
            raise RuntimeError("expected one actual onset per free answer")
        traces = {}
        for case, (event, raw) in zip(cases, pending):
            k = case.key
            rank = data["rows"][k]["full_rank"][0]
            if event != rank["eventful"] or data_sha256(loop.decoder_input(raw)) != rank["feature_sha256"]:
                raise RuntimeError("unmatched free decoder input")
            readings[k] = raw if event else None
            traces[k] = dict(raw=data_sha256(raw), distance=None)
            if reference is not None and reference[k] is not None and event:
                traces[k]["distance"] = drift(loop, reference[k], raw)
        emit(stage, **data, features=traces)

    with patch.object(core, "_language_token_distribution", observe):
        rows = measure(runtime, cases, ids, name, report)
    return rows, readings


def record(runtime, train, ids, emit, free_rows=None):
    """Capture supervised, pre-sleep pairs only. Keep partial observations in the ledger."""
    c = runtime.core_organism
    entry = owner(runtime)
    bank, records = {}, {}
    generate = partial(c.pure_neural_generate_response, query_preparation_mode="consistent")
    with patch.object(c, "pure_neural_generate_response", generate), ExternalEvaluationBackupCache() as cache:
        for case in train:
            if case.split != "train" or case.key in records:
                raise ValueError("invalid training set")
            x, y, rec = capture(c, case, ids, cache, recovery=1, release=True)
            if free_rows is not None:
                onset = free_rows[case.key]["full_rank"][0]
                if any(onset[k] != rec["positions"][0][k] for k in ("feature_sha256", "eventful", "target")):
                    raise RuntimeError("mismatched supervised and free onset")
            records[case.key] = rec
            if len(x) == 2:
                bank[case.key] = training_arrays([(x, y, rec)])
    if owner(runtime) != entry:
        raise RuntimeError("teaching capture changed the organism")
    emit("capture", entry=entry, records=records, complete=list(bank), digest=data_sha256(bank))
    return bank


def advance(core, steps):
    """Age the organism using ordinary ticks with native learning enabled."""
    start = int(core.chemistry.tick)
    stim = torch.zeros(core.life.n_input)
    for i in range(steps):
        core.life.tick(core, stim.clone())
        if (not core.chemistry.is_awake or core.chemistry.tick != start+i+1
                or not core.learning_enabled or not core.life.learning_enabled):
            raise RuntimeError("ordinary wake interval interrupted")


def finish(runtime, mode, samples, replay, limit, protections=None, *, regulation="phase"):
    if regulation not in ("phase", "calcium"):
        raise ValueError("unrecognized recovery policy")
    core = runtime.core_organism
    original = core.external_sleep_phase_fn
    changes = []

    def boundary(old, new):
        original(old, new)
        if (old, new) == ("nrem", "rem"):
            if (changes or runtime.evaluation_depth or not core.learning_enabled
                    or not core.life.learning_enabled or core.chemistry.phase != "rem"
                    or core.life.sleep_report.get("sws_skipped_reason")
                    or "cortical_sws_consolidation" not in core.life.sleep_report):
                raise RuntimeError("invalid consolidation boundary")
            change = None
            if protections is not None:
                from .protection import protected_fit
                change = protected_fit(core.spiking_language_loop, samples, replay, protections)
            elif mode != "native":
                change = consolidate(core.spiking_language_loop, samples, replay, mode)
            changes.append(dict(tick=int(core.chemistry.tick), fit=change))

    with patch.object(core, "external_sleep_phase_fn", boundary), \
         patch.object(core, "scco_metabolic_mode", regulation, create=True):
        result = runtime.sleep_cycle(requested=False, max_ticks=limit)
    if len(changes) != 1:
        raise RuntimeError("missing REM boundary")
    return changes[0], summary(runtime, result)


def run(runtime, args, pin, emit):
    c = runtime.core_organism
    ids = list(range(VOCAB_SIZE))
    loop = c.spiking_language_loop
    loop.ensure_tokens(ids)
    check_vocab(c, ids)
    cases = curriculum(c)
    train = [q for q in cases if q.split == "train"]
    if c.eos_token_id != 50256 or set(c._id_to_token_raw) != set(ids):
        raise RuntimeError("expected the public BPE vocabulary")
    conflict = getattr(args, "conflict", False)
    schema = "flat.conflict.v1" if conflict else "flat.wake.v1"
    emit("start", schema=schema, owner=owner(runtime), seed=args.seed, order=args.order,
         cases=[asdict(q) for q in cases], source=pin, torch=str(torch.__version__), assets=LOCAL_ASSET_SHA)
    teach(c, train, args.order[0], 0, emit)
    first = measure(runtime, cases, ids, "first", emit)
    teach(c, train, args.order[1], 3, emit)
    learned = measure(runtime, cases, ids, "learned", emit)
    banks = [record(runtime, train, ids, emit, learned)]
    advance(c, 800)
    banks.append(record(runtime, train, ids, emit))
    advance(c, 800)
    before, reference = evaluate(runtime, cases, ids, "before", emit)
    banks.append(record(runtime, train, ids, emit, before))
    if set(banks[-1]) != {q.key for q in train}:
        raise RuntimeError("incomplete final training anchors")
    if conflict:
        from .protection import observe_successes, recombine
        probes = recombine(train)
        if len({tuple(c.encode_text(q.prompt)) for q in probes+cases}) != len(probes)+len(cases):
            raise RuntimeError("duplicate or contaminated protection question")
        cross = observe_successes(runtime, probes, ids, "cross", emit)
    bank_pin = data_sha256(banks)
    risks = {}
    for q in train:
        past = [learned[q.key]]
        if q.family == args.order[0]:
            past.insert(0, first[q.key])
        risks[q.key] = forgetting(past, before[q.key], c.eos_token_id)
    awake = Snapshot(runtime)
    emit("entry", risks=risks, state=physiology(c), owner=awake.entry, bank=bank_pin)
    prefix = int(c.chemistry.physiology_cfg.nrem_min_ms)-1
    with observe_bout(runtime, train, risks, True) as observation:
        window = runtime.sleep_cycle(requested=True, max_ticks=500)
    emit("window", gate=window["hippocampus_swr_gate"], write=window["hippocampus_swr_cortical_write"],
         observation=observation, state=physiology(c))
    replay = confirmed(observation)
    if len(replay) != 4 or len(set(replay)) != 4 or c.chemistry.tick != awake.entry["tick"]+500:
        raise RuntimeError("incomplete physical SWR")
    with patch.object(c, "scco_metabolic_mode", "phase", create=True):
        runtime.sleep_cycle(requested=False, max_ticks=prefix-500)
    fork = Snapshot(runtime)
    if c.chemistry.phase != "nrem" or fork.entry["tick"] != awake.entry["tick"]+prefix:
        raise RuntimeError("invalid shared NREM fork")
    emit("fork", owner=fork.entry, state=physiology(c), replay=replay, regulation="phase",
         from_tick=awake.entry["tick"]+500)
    control = multi_projector = None
    limit = c.life.cfg.max_sleep_ticks-prefix
    modes = ("native", "single", "multi", "stable")
    extras = {}
    if conflict:
        # A separate, unmodified continuation. Neither scored endpoint nor
        # any heldout question is observed to construct the preview bank.
        fork.restore()
        try:
            change, control = finish(runtime, "native", banks, replay, limit)
            advance(c, 300)
            emit("preview", fork=fork.entry, change=change, sleep=control, state=physiology(c),
                 owner=owner(runtime))
            preview = observe_successes(runtime, train, ids, "preview", emit)
        finally:
            fork.restore()
        extras = {"guard": {"cross": cross}, "forecast": {"cross": cross, "preview": preview}}
        protection_pin = data_sha256(extras)
        emit("restored", owner=owner(runtime), protection=protection_pin)
        modes = ("multi", "guard", "forecast")
    for mode in modes:
        fork.restore()
        change, sleep = finish(runtime, mode, banks, replay, limit, extras.get(mode))
        if control is None:
            control = sleep
        if sleep != control or sleep["write"] != window["hippocampus_swr_cortical_write"]:
            raise RuntimeError("unmatched sleep or SWR dose")
        end = owner(runtime)
        if mode == "multi":
            multi_projector = end["projector"]
        if mode in extras and change["fit"]["proposal"]["after"] != multi_projector:
            raise RuntimeError("different proposal before projection")
        if mode == "stable" and end["projector"] != multi_projector:
            raise RuntimeError("axis comparison changed projector weights")
        emit("wake", name=mode, fork=fork.entry, change=change, sleep=sleep, end=end)
        evaluate(runtime, cases, ids, mode, emit, reference)
        advance(c, 600)
        late = owner(runtime)
        if late["projector"] != end["projector"]:
            raise RuntimeError("readout changed during ordinary waking")
        emit("delay", name=mode, state=physiology(c), owner=late)
        evaluate(runtime, cases, ids, mode+"_late", emit, reference)
    awake.restore()
    if conflict and data_sha256(extras) != protection_pin:
        raise RuntimeError("protection observations changed")
    if data_sha256(banks) != bank_pin or provenance(conflict) != pin:
        raise RuntimeError("mutated calibration or source")
    emit("complete", source=pin, restored=owner(runtime), bank=bank_pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--order", choices=("AB", "BA"), required=True)
    parser.add_argument("--seed", type=int, default=1877)
    parser.add_argument("--conflict", action="store_true", help="compare conflict protection to multi")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("invalid seed")
    for name, digest in LOCAL_ASSET_SHA.items():
        if hashlib.sha256((args.assets/"data/gpt2"/name).read_bytes()).hexdigest() != digest:
            parser.error("unexpected tokenizer assets")
    pin = provenance(args.conflict)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    start = time.monotonic()
    with args.out.open("x", encoding="utf-8") as out:
        def emit(stage, **data):
            print(json.dumps(dict(stage=stage, seconds=time.monotonic()-start, **data),
                             allow_nan=False, separators=(",", ":")), file=out, flush=True)

        with ZiwagoOrganism(root=args.assets, workers=1, cpu_threads=1, seed=args.seed,
                            auto_load_checkpoint=False, cortical_shape=(4, 256),
                            speech_representation="coincidence") as runtime:
            run(runtime, args, pin, emit)


if __name__ == "__main__":
    main()
