"""One disposable, fully clocked sleep factorial on the native AB panel."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from functools import wraps
import hashlib
import json
from pathlib import Path
import random
import time
from unittest.mock import patch

import numpy as np
import torch

from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.trainer_handoff import data_sha256
from .consolidate import RecordingPolicy, consolidate, drift_axis, training_matrix
from .run import (LOCAL_ASSET_SHA, VOCAB_SIZE, check_vocab, evaluate, idle_control, make_cases,
                  owner, schedule, signature, train, transfer_panel)

MODES = ("native", "axis", "replay", "joint")


def source():
    here = Path(__file__).parent
    return {**signature(), "sleep_probe": {
        name: hashlib.sha256((here/name).read_bytes()).hexdigest()
        for name in ("consolidate.py", "sleep.py")}}


def identity(runtime):
    return {**owner(runtime.core_organism), "outer": data_sha256(runtime.export_v19_state())}


class Snapshot:
    def __init__(self, runtime):
        self.runtime = runtime
        self.entry = identity(runtime)
        self.core = runtime.core_organism.export_runtime_state()
        self.outer = copy.deepcopy(runtime.export_v19_state())

    def restore(self):
        r = self.runtime
        r.core_organism.load_runtime_state(self.core, remove_missing_attributes=True)
        r.load_v19_state(copy.deepcopy(self.outer))
        if identity(r) != self.entry:
            raise RuntimeError("runtime or outer modules failed to restore")


def panel(runtime, cases, ids, emit, label, reference=None):
    """Observe actual onset reads in the free rollout. No extra forward pass."""
    core = runtime.core_organism
    original = core._language_token_distribution
    pending, measured = [], {}
    before = identity(runtime)

    @wraps(original)
    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        pos = args[2] if len(args) > 2 else kwargs["pos"]
        if pos == 0:
            loop = core.spiking_language_loop
            raw = loop.last_features.detach().clone()
            pending.append((bool(loop.last_spike_nonzero), raw, loop.decoder_input(raw)))
        return result

    def record(stage, **item):
        if stage == "free":
            row = item["row"]
            key, rank = row["case_id"], row["full_rank"][0]
            if len(pending) != 1 or key in measured:
                raise RuntimeError("unmatched onset")
            event, raw, read = pending.pop()
            if event != rank["eventful"] or data_sha256(read) != rank["feature_sha256"]:
                raise RuntimeError("onset read mismatch")
            measured[key] = (event, raw)
            item["raw_sha256"] = data_sha256(raw)
            item["distance"] = None
            if reference is not None and event and reference[key][0]:
                ref = reference[key][1]
                project = core.spiking_language_loop.decoder_input
                item["distance"] = dict(raw=float((raw-ref).norm()),
                                        projected=float((read-project(ref)).norm()),
                                        deployed=float((read-ref).norm()))
        emit(stage, **item)

    with patch.object(core, "_language_token_distribution", observe):
        evaluate(core, cases, ids, record, label)
    if pending or len(measured) != len(cases) or identity(runtime) != before:
        raise RuntimeError("panel modified the owner")
    return measured


def sleep_receipt(result):
    gate = result["hippocampus_swr_gate"]
    hippo = result["hippocampus_sleep"]
    sws = result["cortical_sws_consolidation"]
    rem = result["cortical_rem_sprouting"]
    return dict(nrem_ticks=gate["nrem_ticks"], gate=gate,
                swr_skipped_reason=hippo.get("swr_skipped_reason"),
                swr_episodes=len(hippo.get("replayed", [])),
                apical_updates=result["hippocampus_swr_cortical_write"]["apical_replay_updates"],
                replay_events=result["replay_events"], replay_synapses=result["replay_synapses"],
                sws={k: sws[k] for k in ("transferred_synapses", "applied_transfer_l1",
                                          "edges_pruned", "edges_sprouted")},
                rem_edges=rem["edges_created"], rem_skip=rem.get("skipped_reason"),
                rem_pairs=rem.get("pairs_with_traces"), homeostasis=result["sws_homeostasis"])


def finish_sleep(runtime, mode, apply, remaining):
    """Run the original transition hook first. Commit at most once inside that tick."""
    core = runtime.core_organism
    original = core.external_sleep_phase_fn
    changes = []

    def hook(old, new):
        original(old, new)
        if (old, new) == ("nrem", "rem"):
            if (changes or core.chemistry.phase != "rem" or not core.learning_enabled
                    or not core.life.learning_enabled or runtime.evaluation_depth
                    or core.life.sleep_report.get("sws_skipped_reason")
                    or "cortical_sws_consolidation" not in core.life.sleep_report):
                raise RuntimeError("inadmissible SWS transition")
            changes.append(dict(tick=int(core.chemistry.tick), **apply(mode)))

    with patch.object(core, "external_sleep_phase_fn", hook):
        result = runtime.sleep_cycle(requested=False, max_ticks=remaining)
    if not result["completed"] or not core.chemistry.is_awake or len(changes) != 1:
        raise RuntimeError("sleep did not complete exactly one NREM to REM transition")
    return changes[0], sleep_receipt(result)


def run(runtime, args, emit, initial_source, assets):
    core = runtime.core_organism
    loop = core.spiking_language_loop
    ids = list(range(VOCAB_SIZE))
    loop.ensure_tokens(ids)
    check_vocab(core, ids)
    cases = make_cases(core.encode_text)
    extra = transfer_panel(cases)
    if set(core._id_to_token_raw) != set(ids) or core.eos_token_id != 50256:
        raise RuntimeError("noncanonical vocabulary")
    emit("start", schema="flat.sleep.v1", owner=identity(runtime), seed=args.seed,
         source=initial_source, torch=str(torch.__version__), assets=assets,
         cases=[asdict(c) for c in cases], transfer=[asdict(c) for c in extra],
         order=args.order, policy="compensated", modes=MODES)
    policy = RecordingPolicy(core.eos_token_id)
    for index, family in enumerate(args.order):
        if index:
            emit("protection", **policy.start_second(loop.w_projector))
        for wave in range(1, 4-index):
            policy.prepare(schedule(cases, family, wave))
            ticks = train(core, cases, policy, family, wave, bool(index), emit)
            if policy.pending or ticks != 120 or not core.chemistry.is_awake:
                raise RuntimeError("incomplete awake lessons")
        if not index:
            panel(runtime, cases, ids, emit, "first")
    ref = panel(runtime, cases, ids, emit, "before")
    x, y, repeats, selected = training_matrix(policy.traces, cases, core.eos_token_id)
    axis, report = drift_axis(x, y, repeats)
    pin = data_sha256((x, y, axis))
    emit("memory", **report, read_count=len(policy.traces), selected=selected,
         repeats=repeats, memory_sha256=pin, targets=y)
    awake = Snapshot(runtime)

    def apply(mode):
        check_vocab(core, ids)
        if data_sha256((x, y, axis)) != pin:
            raise RuntimeError("trace bank changed")
        return consolidate(core.spiking_language_loop, x, y, axis, mode)

    # Share every tick up to one tick before the earliest legal REM onset.
    start = awake.entry["clock"]
    prefix = int(core.chemistry.physiology_cfg.nrem_min_ms) - 1
    budget = core.life.cfg.max_sleep_ticks
    if not 0 < prefix < budget or not core.chemistry.is_awake:
        raise RuntimeError("invalid native sleep budget")
    first = runtime.sleep_cycle(requested=True, max_ticks=prefix)
    if (first["completed"] or core.chemistry.phase != "nrem"
            or int(core.chemistry.tick) != start + prefix):
        raise RuntimeError("invalid NREM prefix")
    fork = Snapshot(runtime)
    emit("nrem", awake=awake.entry, fork=fork.entry, prefix=prefix, budget=budget,
         nrem_min_ms=core.chemistry.physiology_cfg.nrem_min_ms,
         rem_duration_ms=core.chemistry.physiology_cfg.rem_duration_ms)
    elapsed = None
    for mode in MODES:
        fork.restore()
        change, sleep = finish_sleep(runtime, mode, apply, budget-prefix)
        actual = int(core.chemistry.tick) - start
        if elapsed is not None and actual != elapsed:
            raise RuntimeError("unequal sleep duration")
        elapsed = actual
        emit("wake", label=mode, fork=fork.entry, owner=identity(runtime), ticks=actual,
             change=change, sleep=sleep, events=core.chemistry.phase_events[-3:])
        panel(runtime, cases, ids, emit, mode, ref)
        if mode in ("native", "joint"):
            panel(runtime, extra, ids, emit, mode+"_transfer")
    del fork
    awake.restore()
    idle = idle_control(core, elapsed)
    rest = identity(runtime)
    emit("quiet", entry=awake.entry, owner=rest, ticks=elapsed, **idle)
    panel(runtime, cases, ids, emit, "quiet", ref)
    change = apply("joint")
    emit("awake_apply", entry=rest, owner=identity(runtime), change=change)
    panel(runtime, cases, ids, emit, "quiet_joint", ref)
    awake.restore()
    if source() != initial_source:
        raise RuntimeError("source changed during measurement")
    emit("complete", restored=identity(runtime), source=initial_source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1877)
    parser.add_argument("--order", choices=("AB", "BA"), default="AB")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("invalid seed")
    assets = {k: hashlib.sha256((args.assets/"data/gpt2"/k).read_bytes()).hexdigest()
              for k in LOCAL_ASSET_SHA}
    if assets != LOCAL_ASSET_SHA:
        raise ValueError("unverified BPE assets")
    initial_source = source()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    start = time.monotonic()
    with args.out.open("x", encoding="utf-8") as out:
        def emit(stage, **data):
            print(json.dumps(dict(stage=stage, elapsed=time.monotonic()-start, **data),
                             allow_nan=False, separators=(",", ":")), file=out, flush=True)
        with ZiwagoOrganism(root=args.assets, workers=1, cpu_threads=1, seed=args.seed,
                            auto_load_checkpoint=False, cortical_shape=(4, 256),
                            speech_representation="coincidence") as runtime:
            run(runtime, args, emit, initial_source, assets)


if __name__ == "__main__":
    main()
