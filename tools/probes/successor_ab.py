"""Paired, disposable native Flat test. No checkpoint input or live promotion."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import native_full_vocab_retention as native
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

BASE = "66bd740a94804974921c4d4e96e6f6cfeeb805ce"
SHAPE = (4, 256)
POLICY = dict(recovery=1, release=True)
MAX_TOKENS = 3
MAX_TICKS = 3000
MAX_SECONDS = 1200
RIDGE = 0.1


def panel(core):
    cases, colors = native.panel(core, size="tiny")
    # Same assignments and questions across a clean scene, a delay after
    # encoding, and an intervening content word *inside* the association.
    for i, objects in enumerate((("ticket", "jacket"), ("mirror", "garden"))):
        for family in ("new", "delay", "gap"):
            modifier = " clearly" if family == "gap" else ""
            delay = " Music plays nearby. A quiet river flows outside." if family == "delay" else ""
            pair = f"{family}-{i}"
            for assignment in range(2):
                palette = native.COLORS["A"][::1-2*assignment]
                scene = (f"The {objects[0]} is{modifier} {palette[0]} and "
                         f"the {objects[1]} is{modifier} {palette[1]}.")
                for role, obj in enumerate(objects):
                    prompt = f"{scene}{delay} Give the color of the {obj}."
                    color = palette[role]
                    cases.append(native.Case(f"{pair}-{assignment}-{role}", family,
                                 "heldout", "role", prompt, colors[color], color,
                                 pair, assignment, role))
    if (len({tuple(core.encode_text(c.prompt)) for c in cases}) != len(cases)
            or len({c.key for c in cases}) != len(cases)):
        raise ValueError("Duplicate prompt or key")
    return cases


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return dict(runtime_source_sha256=runtime_source_sha256(),
                files={p.relative_to(ROOT).as_posix(): sha(p) for p in
                       (Path(__file__).resolve(), Path(native.__file__).resolve(),
                        ROOT / "tools/limited_run.py", *sorted(
                            (ROOT / "ziwago/cognition/language/assets").glob("*.json")))})


def write_line(stream, **fields):
    print(json.dumps(fields, allow_nan=False, sort_keys=True, separators=(",", ":")),
          file=stream, flush=True)


def fit(core, anchor, ids, rows, out, stage):
    x, y = native.training_arrays(rows)
    w, supported, details = native.centered_ridge(anchor, x, y, ids, ridge=RIDGE)
    # This objective shares a single column for all unseen tokens. Save the
    # exact FP32 values losslessly, without storing 50,252 duplicate columns.
    other = next(i for i in ids if i not in supported)
    columns = {str(i): w[:, i].tolist() for i in supported}
    write_line(out, kind="fit", stage=stage, details=details, labels=list(y),
               captures=[row[2]["key"] for row in rows], projector_sha=data_sha256(w),
               supported_columns=columns, common_column=w[:, other].tolist())
    core.spiking_language_loop.w_projector.copy_(w)
    native.check_vocab(core, ids)


@torch.no_grad()
def experiment(core, ids, cases, out):
    loop = core.spiking_language_loop
    anchor = loop.w_projector.clone()
    start = time.monotonic()
    ticks = 0

    def charge(extra):
        nonlocal ticks
        ticks += extra
        if ticks > MAX_TICKS or time.monotonic() - start > MAX_SECONDS:
            raise TimeoutError("Diagnostic budget exhausted")

    def snapshot():
        return native.digest(core)

    initial = snapshot()
    non_w = native.digest(core, omit_W=True)
    write_line(out, kind="owner", state=initial, non_w=non_w, anchor=data_sha256(anchor),
               vocabulary_sha=data_sha256(list(ids)), eos=core.eos_token_id)

    def capture(family, mode):
        print(f"capture {family} {mode}", flush=True)
        before = snapshot()
        rows = []
        with native.ExternalEvaluationBackupCache() as cache:
            for case in cases:
                if case.family != family or case.split != "train":
                    continue
                charge(0)
                row = native.capture(core, case, ids, cache, query_mode=mode, **POLICY)
                charge(row[2]["physical_ticks"])
                write_line(out, kind="capture", mode=mode, receipt=row[2],
                           features=[v.tolist() for v in row[0]], labels=row[1])
                rows.append(row)
        attest("capture_" + family + "_" + mode, before)
        return rows

    def attest(stage, before):
        after = snapshot()
        if before != after or native.digest(core, omit_W=True) != non_w:
            raise RuntimeError(f"Native state changed during {stage}")
        write_line(out, kind="restore", stage=stage, before=before, after=after,
                   non_w=non_w, projector_sha=data_sha256(loop.w_projector), ticks=ticks)

    def evaluate(stage, mode, selection):
        print(f"evaluate {stage} {mode}", flush=True)
        before = snapshot()
        with native.ExternalEvaluationBackupCache() as cache:
            for case in selection:
                charge(0)
                raw = native.free(core, case, ids, cache, query_mode=mode, record_cue=True,
                                  max_tokens=MAX_TOKENS, **POLICY)
                charge(raw["physical_ticks"])
                write_line(out, kind="free", stage=stage, row=raw)
        attest(stage, before)

    lexical = [c for c in cases if c.contrast == "lexical"]
    primary = [c for c in cases if c.family == "R" and c.split == "heldout"]
    try:
        # Exactly one shared native A then B pretraining path. Only the R
        # teaching pass and free query mode vary across the two fits.
        a = capture("A", "native")
        fit(core, anchor, ids, a, out, "lexical_A")
        b = capture("B", "native")
        fit(core, anchor, ids, a+b, out, "lexical_AB")
        evaluate("before_R", "native", lexical)
        shared = loop.w_projector.clone()
        for stage, mode in (("A", "native"), ("B", "successor")):
            loop.w_projector.copy_(shared)
            r = capture("R", mode)
            fit(core, anchor, ids, a+b+r, out, stage)
            evaluate(stage, mode, cases)
            if stage == "A":
                evaluate("A_weights_successor", "successor", primary)
            else:
                evaluate("B_weights_native", "native", primary)
                evaluate("B_weights_shift", "successor_shift", primary)
    finally:
        loop.w_projector.copy_(anchor)
    restored = snapshot()
    if initial != restored:
        raise RuntimeError("Initial state not restored")
    write_line(out, kind="end", restored=restored, ticks=ticks, release_permitted=False,
               swr_skipped_reason="read_only_free_generation_no_sleep_requested")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    assets = {name: sha(args.assets / "data/gpt2" / name) for name in native.LOCAL_ASSET_SHA}
    if assets != native.LOCAL_ASSET_SHA:
        raise ValueError("Tokenizer assets differ from pinned GPT-2 BPE")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    source = sources()
    core = native.ZiwagoPureSynapticDialogueOrganismV14(
        root=args.assets, workers=1, cpu_threads=1, seed=args.seed, cortical_shape=SHAPE,
        speech_representation="coincidence", collect_telemetry=False)
    try:
        cases = panel(core)
        ids = tuple(range(native.VOCAB_SIZE))
        if set(core._id_to_token_raw) != set(ids) or core.eos_token_id != 50256:
            raise RuntimeError("Wrong BPE inventory")
        loop = core.spiking_language_loop
        loop.ensure_tokens(ids)
        native.check_vocab(core, ids)
        core.learning_enabled = core.life.learning_enabled = loop.learning_enabled = False
        core.online_learning_enabled = core.dialogue_writes_enabled = False
        core.external_online_learning_allowed = False
        with (args.out / "trace.jsonl").open("x", encoding="utf-8") as out:
            write_line(out, kind="config", source=source, base=BASE, seed=args.seed,
                       versions=dict(python=platform.python_version(), torch=torch.__version__,
                                     numpy=np.__version__, platform=sys.platform),
                       assets=assets, shape=SHAPE, vocab=len(ids), policy=POLICY,
                       threads=torch.get_num_threads(), ridge=RIDGE, max_ticks=MAX_TICKS,
                       max_seconds=MAX_SECONDS, max_tokens=MAX_TOKENS, cases=[asdict(c) for c in cases])
            experiment(core, ids, cases, out)
            if source != sources():
                raise RuntimeError("Source changed during experiment")
    finally:
        core.close()
    print("trace.jsonl", sha(args.out / "trace.jsonl"))


if __name__ == "__main__":
    main()
