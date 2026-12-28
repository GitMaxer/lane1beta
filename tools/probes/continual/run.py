"""One disposable, full-vocabulary, sequential Flat experiment per process."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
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
    Case, ExternalEvaluationBackupCache, LOCAL_ASSET_SHA, VOCAB_SIZE,
    ZiwagoPureSynapticDialogueOrganismV14 as Flat, check_vocab, digest, free,
    source_identity,
)
from ziwago.app import tokenizer
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from .policy import TrainingPolicy, POLICIES


# Same short panel as #44. Each object occurs with both colors.
PANEL = {
    "A": (("tan", "red"), ("hat", "cup"), ("jar", "rug")),
    "B": (("blue", "pink"), ("pen", "box"), ("bag", "mat")),
}
TEMPLATES = (
    "The {obj} is painted {color}. Report its color.",
    "A {color} {obj} sits here. Name its color.",
)


def make_cases(encode):
    cases = []
    for family, (colors, train, heldout) in PANEL.items():
        for split, objects in (("train", train), ("heldout", heldout)):
            for i, obj in enumerate(objects):
                for color in colors:
                    target, = encode(color)
                    pair = f"{family}-{split}-{i}"
                    prompt = TEMPLATES[i].format(obj=obj, color=color)
                    cases.append(Case(f"{pair}-{color}", family, split, "short",
                                      prompt, target, color, pair, -1, -1))
    if (len({tuple(encode(c.prompt)) for c in cases}) != 16
            or len({c.target for c in cases}) != 4):
        raise ValueError("ambiguous tokenization")
    return cases


def transfer_panel(cases):
    """Same heldout object and color, crossed templates or an unseen question."""
    extra = []
    for case in cases:
        if case.split != "heldout":
            continue
        index = int(case.pair.rsplit("-", 1)[1])
        obj = PANEL[case.family][2][index]
        alternate = TEMPLATES[1-index]
        novel = "Look at the {color} {obj}. What color do you see?"
        for name, template in (("swapped", alternate), ("novel", novel)):
            extra.append(replace(case, key=f"{name}-{case.key}", contrast=name,
                                 pair=f"{name}-{case.pair}",
                                 prompt=template.format(obj=obj, color=case.color)))
    if len({c.prompt for c in [*cases, *extra]}) != 32:
        raise ValueError("overlapping transfer prompt")
    return extra


def schedule(cases, family, wave):
    """Match #44 AB chronology. Keep a family's order fixed even in BA."""
    train = [c for c in cases if c.family == family and c.split == "train"]
    if len(train) != 4 or wave not in (1, 2, 3):
        raise ValueError("expected four train cases and wave 1..3")
    result = []
    for repeat in range(3):
        for j in range(2):
            pair = train[2*j:2*j+2]
            if pair[0].pair != pair[1].pair or pair[0].target == pair[1].target:
                raise ValueError("invalid training contrast")
            reverse = (wave - 1 + (family == "B") + repeat + j) % 2
            result.extend(reversed(pair) if reverse else pair)
    return result


def owner(core):
    return {"state": digest(core), "clock": int(core.chemistry.tick),
            "projector": data_sha256(core.spiking_language_loop.w_projector)}


def evaluate(core, cases, ids, emit, label):
    before = owner(core)
    generate = partial(core.pure_neural_generate_response, query_preparation_mode="consistent")
    with patch.object(core, "pure_neural_generate_response", generate), ExternalEvaluationBackupCache() as cache:
        for case in cases:
            row = free(core, case, ids, cache, recovery=1, release=True, max_tokens=3)
            emit("free", label=label, row=row)
    check_vocab(core, ids)
    after = owner(core)
    if before != after:
        raise RuntimeError(f"evaluation did not restore {label}")
    emit("restore", label=label, before=before, after=after, count=len(cases))
    return before["projector"]


@contextmanager
def training_window(core, policy, second):
    loop = core.spiking_language_loop
    freeze = second and policy.name != "stock"
    with patch.object(core.life.cfg, "language_full_window", True), \
         patch.object(loop, "learn", policy.wrap(loop, second)), \
         patch.object(loop, "representation_updates_enabled", False if freeze else loop.representation_updates_enabled), \
         patch.object(loop, "mesh_synapse_updates_enabled", False if freeze else loop.mesh_synapse_updates_enabled):
        yield


def frozen_digest(core):
    loop = core.spiking_language_loop
    mesh = core.moe_cortex.synaptic_mesh
    return data_sha256((loop.mesh_vector_encoder, loop.temporal_encoder,
                        mesh.zone_connection_weights, mesh.recurrent_connection_weights,
                        core.moe_cortex.w_router))


def idle_control(core, ticks=360):
    """Advance the actual awake clock without presentations or training lessons."""
    if type(ticks) is not int or ticks < 1:
        raise ValueError("invalid idle duration")
    life, loop = core.life, core.spiking_language_loop
    if not core.chemistry.is_awake:
        raise RuntimeError("idle control needs an awake start")
    before = int(core.chemistry.tick)
    weights = (frozen_digest(core), data_sha256(loop.w_projector))
    clocks = []
    with patch.object(core, "learning_enabled", False), \
         patch.object(life, "learning_enabled", False), \
         patch.object(loop, "learning_enabled", False):
        for i in range(ticks):
            life.tick(core, torch.zeros(life.n_input), token_event=False,
                      hippocampal_learning_override=False)
            clocks.append(int(core.chemistry.tick))
            if clocks[-1] != before + i + 1 or not core.chemistry.is_awake:
                raise RuntimeError(f"idle control diverged at {clocks[-1]} in {core.chemistry.phase}")
    after = (frozen_digest(core), data_sha256(loop.w_projector))
    if after != weights:
        raise RuntimeError("monitored weights changed during idle control")
    return dict(clocks=clocks, before=weights, after=after, phase=core.chemistry.phase)


def train(core, cases, policy, family, wave, second, emit, *, idle_first=False):
    lessons = schedule(cases, family, wave)
    pairs = [TokenizedDialogPair("ask_to_test_ca3_source", core.encode_text(c.prompt),
                                 [c.target], 1., split="train") for c in lessons]
    before = int(core.chemistry.tick)
    frozen = frozen_digest(core) if second and policy.name != "stock" else None
    wave_idx = wave + 3 * (second or idle_first)
    with training_window(core, policy, second):
        result = core.train_wave_with_neuromodulator_reward(
            pairs, wave_idx=wave_idx, training_modules=("spiking", "dendritic", "hippocampus"),
            query_preparation_mode="consistent", mesh_recovery_extra_windows=0)
    ticks = int(core.chemistry.tick) - before
    if frozen is not None and frozen_digest(core) != frozen:
        raise RuntimeError("frozen encoder, Mesh or router changed")
    emit("train", family=family, wave=wave, wave_idx=wave_idx, ticks=ticks, schedule=[c.key for c in lessons],
         frozen_sha256=frozen,
         credits=policy.take_receipts(), updated=result["spiking_token_updates"],
         eventless=result["spiking_eventless_tokens"], awake=bool(core.chemistry.is_awake))
    return ticks


def signature():
    here = Path(__file__).parent
    return {**source_identity(), "probe": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                           for f in (here/"run.py", here/"policy.py")}}


def restore_branch(core, snapshot, expected):
    """Return to the common post-training boundary with native transactional restore."""
    core.load_runtime_state(snapshot, remove_missing_attributes=True)
    if owner(core) != expected:
        raise RuntimeError("common first-stage owner was not restored")


def shared_prefix(primary, control):
    """Both logs describe the one physical trajectory up to the fork."""
    def emit(stage, **data):
        primary(stage, **data)
        if control is not None:
            if stage == "start":
                data = dict(data, policy="stock")
            control(stage, **data)
    return emit


def experiment(args, emit, control=None):
    assets = {k: hashlib.sha256((args.assets/"data/gpt2"/k).read_bytes()).hexdigest()
              for k in LOCAL_ASSET_SHA}
    if assets != LOCAL_ASSET_SHA:
        raise ValueError("public GPT-2 BPE asset pin mismatch")
    initial_source = signature()
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    core = Flat(root=args.assets, workers=1, cpu_threads=1, seed=args.seed,
                cortical_shape=(4, 256), speech_representation="coincidence", collect_telemetry=False)
    try:
        ids = list(range(VOCAB_SIZE))
        loop = core.spiking_language_loop
        loop.ensure_tokens(ids)
        check_vocab(core, ids)
        if set(core._id_to_token_raw) != set(ids) or not core.learning_enabled or not loop.learning_enabled:
            raise RuntimeError("expected canonical vocabulary and learning-enabled owner")
        cases = make_cases(core.encode_text)
        policy = TrainingPolicy(args.policy, core.eos_token_id)
        prefix = shared_prefix(emit, control)
        prefix("start", schema=1, source=initial_source, assets=assets, torch=str(torch.__version__),
               order=args.order, policy=args.policy, seed=args.seed, eos=core.eos_token_id,
               transfer=args.transfer, idle_first=args.idle_first, shared_first_stage=control is not None,
               cases=[asdict(c) for c in cases], owner=owner(core))

        def stage(family, active, second, sink):
            for wave in range(1, 4):
                ticks = train(core, cases, active, family, wave, second, sink, idle_first=args.idle_first)
                if ticks != 120 or not core.chemistry.is_awake:
                    sink("abstain", reason="dose_or_phase", ticks=ticks, phase=core.chemistry.phase)
                    raise RuntimeError("unexpected physical dose or non-awake phase")
                if active.guard:
                    active.guard.check_owner(loop.w_projector)
                restored = evaluate(core, cases, ids, sink, f"{family}{120*wave}")
                if active.guard:
                    active.guard.resume_after_restore(loop.w_projector, restored)

        def finish(sink):
            if args.transfer:
                extra = transfer_panel(cases)
                # encode_text warms a cache included in the audited runtime.
                with patch.dict(tokenizer._WORKER_CACHE):
                    if len({tuple(core.encode_text(c.prompt)) for c in [*cases, *extra]}) != 32:
                        raise RuntimeError("transfer panel BPE collision")
                sink("transfer", cases=[asdict(c) for c in extra])
                evaluate(core, extra, ids, sink, "transfer")
            if signature() != initial_source:
                raise RuntimeError("diagnostic source changed during experiment")
            sink("complete", owner=owner(core), source=initial_source)

        evaluate(core, cases, ids, prefix, "initial")
        if args.idle_first:
            prefix("idle", **idle_control(core))
            evaluate(core, cases, ids, prefix, "idle360")
        stage(args.order[0], policy, False, prefix)
        if len(args.order) == 1:
            finish(emit)
            return
        boundary = owner(core)
        snapshot = core.export_runtime_state() if control is not None else None

        def branch(active, sink):
            check_vocab(core, ids)
            if owner(core) != boundary or core.spiking_language_loop is not loop:
                raise RuntimeError("invalid branch entry")
            sink("protection", entry=boundary, **active.start_second(loop.w_projector))
            stage(args.order[1], active, True, sink)
            finish(sink)

        branch(policy, emit)
        if control is not None:
            restore_branch(core, snapshot, boundary)
            del snapshot
            branch(TrainingPolicy("stock", core.eos_token_id), control)
    finally:
        core.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--order", choices=("A", "B", "AB", "BA"), required=True)
    parser.add_argument("--policy", choices=POLICIES, default="stock")
    parser.add_argument("--seed", type=int, default=1877)
    parser.add_argument("--idle-first", action="store_true",
                        help="advance 360 awake zero-input ticks before an A-only or B-only control")
    parser.add_argument("--stock-out", type=Path,
                        help="also measure stock from the exact same first-stage runtime in memory")
    parser.add_argument("--transfer", action="store_true",
                        help="also measure swapped and novel questions after the final wave")
    args = parser.parse_args()
    if len(args.order) == 1 and args.policy != "stock":
        parser.error("single-family controls use stock")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    if args.idle_first and len(args.order) != 1:
        parser.error("--idle-first requires a single family")
    if args.stock_out and (args.policy == "stock" or len(args.order) != 2):
        parser.error("--stock-out requires AB or BA and a protected policy")
    started = time.monotonic()
    with ExitStack() as stack:
        def writer(path):
            out = stack.enter_context(path.open("x", encoding="utf-8"))

            def emit(stage, **data):
                print(json.dumps(dict(stage=stage, elapsed=time.monotonic()-started, **data),
                                 allow_nan=False, separators=(",", ":")), file=out, flush=True)
            return emit
        experiment(args, writer(args.out), writer(args.stock_out) if args.stock_out else None)


if __name__ == "__main__":
    main()
