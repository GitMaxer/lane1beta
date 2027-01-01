"""Public CPU experiment with the real Flat sleep gate, bank and apical writer."""
from __future__ import annotations

import argparse
import copy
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
    Case, ExternalEvaluationBackupCache, LOCAL_ASSET_SHA, VOCAB_SIZE, check_vocab,
    digest, free, source_identity,
)
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism_core import ZiwagoOrganism
from .priority import forgetting
from .replay import observe_bout, physiology
from .transfer import collect, confirmed, transfer


def source():
    return dict(source_identity(), swr={
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("run.py", "replay.py", "priority.py", "transfer.py")})


def owner(runtime):
    c = runtime.core_organism
    return dict(state=digest(c), outer=data_sha256(runtime.export_v19_state()),
                projector=data_sha256(c.spiking_language_loop.w_projector), tick=int(c.chemistry.tick))


class Snapshot:
    def __init__(self, runtime):
        self.runtime = runtime
        self.entry = owner(runtime)
        self.core = runtime.core_organism.export_runtime_state()
        self.outer = copy.deepcopy(runtime.export_v19_state())

    def restore(self):
        r = self.runtime
        r.core_organism.load_runtime_state(self.core, remove_missing_attributes=True)
        r.load_v19_state(copy.deepcopy(self.outer))
        if owner(r) != self.entry:
            raise RuntimeError("unmatched physical state after restore")


def curriculum(core):
    examples = []
    for family, colors, objects in (("A", ("tan", "red"), ("hat", "cup", "jar", "rug")),
                                    ("B", ("blue", "pink"), ("pen", "box", "bag", "mat"))):
        for i, obj in enumerate(objects):
            split = "train" if i < 2 else "heldout"
            pair = f"{family}-{split}-{i%2}"
            for color in colors:
                token, = core.encode_text(color)
                text = (f"The {obj} is painted {color}. Report its color." if i % 2 == 0 else
                        f"A {color} {obj} sits here. Name its color.")
                examples.append(Case(f"{pair}-{color}", family, split, "short", text,
                                     token, color, pair, -1, -1))
    if (len({tuple(core.encode_text(c.prompt)) for c in examples}) != 16
            or len({c.target for c in examples}) != 4):
        raise ValueError("ambiguous tokenization")
    return examples


def teach(core, train_cases, family, offset, emit):
    items = [c for c in train_cases if c.family == family]
    if len(items) != 4 or any(c.split != "train" for c in items):
        raise ValueError("unexpected training set")
    for wave in range(3):
        schedule = []
        for repeat in range(3):
            for j in range(2):
                pair = items[2*j:2*j+2]
                schedule.extend(reversed(pair) if (wave+(family == "B")+repeat+j) % 2 else pair)
        pairs = [TokenizedDialogPair("ask_to_test_ca3_source", core.encode_text(c.prompt),
                                     [c.target], 1., split="train") for c in schedule]
        start = core.chemistry.tick
        with patch.object(core.life.cfg, "language_full_window", True):
            result = core.train_wave_with_neuromodulator_reward(
                pairs, wave_idx=offset+wave+1, training_modules=("spiking", "dendritic", "hippocampus"),
                query_preparation_mode="consistent", mesh_recovery_extra_windows=0)
        if not core.chemistry.is_awake or core.chemistry.tick-start != 120:
            raise RuntimeError("wrong physical training dose")
        emit("train", family=family, wave=wave+1, items=[c.key for c in schedule],
             state=physiology(core), attempts=result["hippocampal_episode_store_attempts"],
             stored=result["hippocampal_episodes_trained"], updates=result["spiking_token_updates"],
             eventless=result["spiking_eventless_tokens"])


def measure(runtime, cases, ids, name, emit):
    c = runtime.core_organism
    before, rows = owner(runtime), {}
    generate = partial(c.pure_neural_generate_response, query_preparation_mode="consistent")
    with patch.object(c, "pure_neural_generate_response", generate), ExternalEvaluationBackupCache() as cache:
        for case in cases:
            rows[case.key] = free(c, case, ids, cache, recovery=1, release=True, max_tokens=3)
    check_vocab(c, ids)
    after = owner(runtime)
    if after != before:
        raise RuntimeError("evaluation mutated owner")
    emit("panel", name=name, before=before, after=after, rows=rows)
    return rows


def summary(runtime, result):
    if not result["completed"] or not runtime.core_organism.chemistry.is_awake:
        raise RuntimeError("incomplete sleep bout")
    hip = result["hippocampus_sleep"]
    return dict(state=physiology(runtime.core_organism), gate=result["hippocampus_swr_gate"],
                events=runtime.core_organism.chemistry.phase_events[-3:],
                write=result["hippocampus_swr_cortical_write"],
                replayed=hip["replayed"], gate_open=hip["swr_gate_open"],
                skip=hip.get("swr_skipped_reason"), direction=hip.get("replay_direction"),
                sws_l1=result["cortical_sws_consolidation"]["applied_transfer_l1"])


def finish(runtime, budget, bank, replayed, enabled):
    c = runtime.core_organism
    changes = []
    original = c.external_sleep_phase_fn

    def hook(old, new):
        original(old, new)
        if (old, new) == ("nrem", "rem"):
            if (changes or runtime.evaluation_depth or not c.life.learning_enabled
                    or not c.learning_enabled or c.life.sleep_report.get("sws_skipped_reason")):
                raise RuntimeError("invalid transfer boundary")
            change = transfer(c.spiking_language_loop, bank, replayed) if enabled else None
            changes.append(dict(tick=int(c.chemistry.tick), transfer=change))

    with patch.object(c, "external_sleep_phase_fn", hook):
        result = runtime.sleep_cycle(requested=False, max_ticks=budget)
    if len(changes) != 1:
        raise RuntimeError("missing REM boundary")
    return changes[0], summary(runtime, result)


def run(runtime, args, emit, pin):
    c = runtime.core_organism
    ids = list(range(VOCAB_SIZE))
    c.spiking_language_loop.ensure_tokens(ids)
    check_vocab(c, ids)
    examples = curriculum(c)
    train = [x for x in examples if x.split == "train"]
    if c.eos_token_id != 50256 or set(c._id_to_token_raw) != set(ids):
        raise RuntimeError("expected public BPE vocabulary")
    emit("start", schema="flat.swr.v1", seed=args.seed, order=args.order, assets=LOCAL_ASSET_SHA,
         source=pin, torch=str(torch.__version__), cases=[asdict(x) for x in examples], owner=owner(runtime))
    teach(c, train, args.order[0], 0, emit)
    first = measure(runtime, examples, ids, "first", emit)
    teach(c, train, args.order[1], 3, emit)
    learned = measure(runtime, examples, ids, "learned", emit)
    immediate = Snapshot(runtime)
    limit = c.life.cfg.max_sleep_ticks
    exposure = 500
    # Matched early gate observation only. Do not score a partial night as a wake.
    early = runtime.sleep_cycle(requested=True, max_ticks=exposure)
    emit("early", entry=immediate.entry, end=physiology(c), gate=early["hippocampus_swr_gate"],
         write=early["hippocampus_swr_cortical_write"], completed=early["completed"])
    immediate.restore()
    observed = [physiology(c)]
    for i in range(1600):
        c.life.tick(c, torch.zeros(c.life.n_input))
        if not c.chemistry.is_awake or c.chemistry.tick != immediate.entry["tick"] + i+1:
            raise RuntimeError("unexpected spontaneous sleep or nonunit clock during matched rest")
        if (i+1) % 100 == 0:
            observed.append(physiology(c))
    emit("rest", entry=immediate.entry, samples=observed, end=owner(runtime))
    del immediate
    before = measure(runtime, examples, ids, "before", emit)
    risks = {}
    for case in train:
        past = [learned[case.key]]
        if case.family == args.order[0]:
            past.insert(0, first[case.key])
        risks[case.key] = forgetting(past, before[case.key], c.eos_token_id)
    entry = owner(runtime)
    bank, records = collect(c, train, ids, before)
    if owner(runtime) != entry:
        raise RuntimeError("teaching observations were not rolled back")
    bank_pin = data_sha256(bank)
    emit("memory", entry=entry, risks=risks, observations=records, bank=bank_pin)
    awake = Snapshot(runtime)
    prefix = int(c.chemistry.physiology_cfg.nrem_min_ms)-1
    for selective, label in ((False, "native"), (True, "selective")):
        awake.restore()
        with observe_bout(runtime, train, risks, selective) as log:
            window = runtime.sleep_cycle(requested=True, max_ticks=exposure)
        emit("window", name=label, entry=awake.entry, end=physiology(c), observation=log,
             gate=window["hippocampus_swr_gate"], write=window["hippocampus_swr_cortical_write"])
        if not log["writes"]:
            raise RuntimeError("no physical SWR writes within the scheduled exposure")
        # From the very same post-SWR state observe an unregulated continuation once.
        # A failed recovery is data, never a license to force wake or score an answer.
        post = Snapshot(runtime)
        if not selective:
            raw = runtime.sleep_cycle(requested=False, max_ticks=limit-exposure)
            emit("recovery_control", entry=post.entry, completed=raw["completed"],
                 state=physiology(c), budget=limit, events=c.chemistry.phase_events[-4:])
            post.restore()
        with patch.object(c, "scco_metabolic_mode", "phase", create=True):
            part = runtime.sleep_cycle(requested=False, max_ticks=prefix-exposure)
        del post
        if part["completed"] or c.chemistry.phase != "nrem" or c.chemistry.tick != entry["tick"]+prefix:
            raise RuntimeError("NREM fork failed")
        fork = Snapshot(runtime)
        emit("nrem", name=label, entry=awake.entry, fork=fork.entry,
             state=physiology(c), regulation="phase", from_tick=entry["tick"]+exposure)
        for enabled in (False, True):
            fork.restore()
            name = label + ("_transfer" if enabled else "")
            with patch.object(c, "scco_metabolic_mode", "phase", create=True):
                change, sleep = finish(runtime, limit-prefix, bank, confirmed(log), enabled)
            if sleep["replayed"] != [w["index"] for w in log["writes"]]:
                raise RuntimeError("actual replay differs from observed writes")
            emit("wake", name=name, fork=fork.entry, end=owner(runtime), change=change, sleep=sleep)
            measure(runtime, examples, ids, name, emit)
        del fork
    awake.restore()
    if source() != pin or data_sha256(bank) != bank_pin:
        raise RuntimeError("source or teaching observations changed")
    emit("complete", source=pin, restored=owner(runtime))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--order", choices=("AB", "BA"), default="AB")
    parser.add_argument("--seed", type=int, default=1877)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("invalid seed")
    for name, pin in LOCAL_ASSET_SHA.items():
        if hashlib.sha256((args.assets/"data/gpt2"/name).read_bytes()).hexdigest() != pin:
            parser.error("unverified public BPE files")
    initial = source()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    start = time.monotonic()
    with args.out.open("x", encoding="utf-8") as out:
        def emit(stage, **fields):
            print(json.dumps(dict(stage=stage, seconds=time.monotonic()-start, **fields),
                             allow_nan=False, separators=(",", ":")), file=out, flush=True)

        with ZiwagoOrganism(root=args.assets, workers=1, cpu_threads=1, seed=args.seed,
                            auto_load_checkpoint=False, cortical_shape=(4, 256),
                            speech_representation="coincidence") as runtime:
            run(runtime, args, emit, initial)


if __name__ == "__main__":
    main()
