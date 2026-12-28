"""Frozen-projector comparison of native 1-step and multiscale sensory recall."""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
from tools.probes import successor_ab as legacy
from ziwago.cognition.language.multiscale import fit_contrast_basis, MAX_LAG, MIN_ENERGY
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

BASE = "b49e51ee92cb771fe1301aac6e05915b99a13b26"
REFERENCE = ROOT / "reports/research/successor_trace"
PINS = {71: "6d83f67373d63579ac1840057c865875e811658a57c91296f2c79ce83734a843",
        83: "a0db812fe4c06cdde4c1f517a72fdd120d5dc1d25b56f96e14f86e2f0a2bd30a"}
MODES = {"A": "successor", "B": "multiscale", "C": "multiscale_rotated"}
CONTROL = {"gap-0", "gap-1", "mixed-42"}
MAX_SECONDS = 1200
MAX_TICKS = 3000
# Insertions are test stimuli only. Count *surviving* native BPE events,
# not whitespace words, when scoring the targeted delay.
MODIFIERS = ("", "visibly", "a rather deep", "still a bright shade of",
             "still a very bright shade of", "still a surprisingly deep dark shade of",
             "what most people would call a bright shade of",
             "what most people would call a very bright shade of",
             "what most people would probably call a very bright shade of")
DESIGNS = (
    ("distance", "equal-00", 0, 0), ("distance", "equal-11", 1, 1),
    ("distance", "equal-22", 2, 2), ("distance", "equal-33", 3, 3),
    ("distance", "equal-44", 4, 4), ("distance", "equal-77", 7, 7),
    ("mixed", "mixed-03", 0, 3), ("mixed", "mixed-42", 4, 2),
    ("mixed", "mixed-17", 1, 7), ("mixed", "mixed-65", 6, 5),
    ("limit", "limit-88", 8, 8), ("lure", "lure-00", 0, 0),
    ("palette", "palette-23", 2, 3),
)


def build_panel(core, reference):
    train_pairs = {}
    cases, meta = [], {}
    for c in reference:
        if c.split == "train":
            if c.contrast == "lexical":
                train_pairs.setdefault(c.pair, []).append(c.prompt)
            continue
        cases.append(c)
        gap = None if c.contrast == "lexical" else int(c.family == "gap")
        meta[c.key] = dict(gap=gap, old=True)
    for family, pair, left, right in DESIGNS:
        objects = ("painting", "clock") if family != "mixed" else ("bowl", "pillow")
        colors = native.COLORS["B" if family == "palette" else "A"]
        for assignment in range(2):
            palette = colors[::-1] if assignment else colors
            clauses = []
            for i, size in enumerate((left, right)):
                modifier = MODIFIERS[size]
                if pair == "equal-11" and i:
                    modifier = "obviously"
                if family == "lure":
                    modifier = f"beside the {palette[1-i]} bench but clearly"
                gap = len(core.clause_content_ids(core.encode_text(modifier)))
                if family != "lure" and gap != size:
                    raise RuntimeError(f"BPE gap drift in {pair}: {size} vs {gap}")
                text = f"the {objects[i]} is " + (modifier+" " if modifier else "") + palette[i]
                clauses.append((text, gap))
            scene = clauses[0][0].capitalize()+" and "+clauses[1][0]+"."
            for role, obj in enumerate(objects):
                key = f"{pair}-{assignment}-{role}"
                prompt = f"{scene} Give the color of the {obj}."
                target, = core.encode_text(palette[role])
                cases.append(native.Case(key, family, "heldout", "role", prompt, target,
                                         palette[role], pair, assignment, role))
                meta[key] = dict(gap=clauses[role][1], old=False)
    if len(meta) != len(cases) or len({tuple(core.encode_text(c.prompt)) for c in cases}) != len(cases):
        raise RuntimeError("Panel identities must be unique")
    # Extra event-level annotations are for the auditor. They never enter recall.
    for c in cases:
        stream = core.clause_content_ids(core.encode_text(c.prompt))
        meta[c.key]["content_ids"] = stream
        gap = meta[c.key]["gap"]
        if gap is not None:
            pos = stream[:-1].index(stream[-1])
            if stream[pos+1+gap] != c.target:
                raise RuntimeError("Annotated gap does not reach the stated target")
    return cases, meta, list(train_pairs.values())


def source():
    files = [Path(__file__).resolve(), Path(native.__file__), Path(legacy.__file__),
             ROOT / "tools/limited_run.py", *sorted(
                 (ROOT / "ziwago/cognition/language/assets").glob("*.json"))]
    return dict(runtime_source_sha256=runtime_source_sha256(),
                files={p.relative_to(ROOT).as_posix(): legacy.sha(p) for p in files})


def load_fit(seed, anchor):
    path = REFERENCE / f"seed{seed}" / "trace.jsonl"
    if legacy.sha(path) != PINS[seed]:
        raise RuntimeError("Historical trace pin mismatch")
    records = [json.loads(row) for row in path.read_bytes().splitlines()]
    fit, = [e for e in records if e["kind"] == "fit" and e["stage"] == "B"]
    if data_sha256(anchor) != records[1]["anchor"]:
        raise RuntimeError("Initial projector changed")
    common = anchor.new_tensor(fit["common_column"])
    w = common[:, None].expand_as(anchor).clone()
    for i, values in fit["supported_columns"].items():
        w[:, int(i)] = anchor.new_tensor(values)
    if data_sha256(w) != fit["projector_sha"]:
        raise RuntimeError("Projector reconstruction failed")
    return w, fit["projector_sha"]


@torch.no_grad()
def run(core, seed, out, assets):
    started = time.monotonic()
    files = source()
    cases, meta, training = build_panel(core, legacy.panel(core))
    ids = tuple(range(native.VOCAB_SIZE))
    if set(core._id_to_token_raw) != set(ids) or core.eos_token_id != 50256:
        raise RuntimeError("Wrong BPE inventory")
    loop = core.spiking_language_loop
    loop.ensure_tokens(ids)
    native.check_vocab(core, ids)
    core.learning_enabled = core.life.learning_enabled = loop.learning_enabled = False
    core.online_learning_enabled = core.dialogue_writes_enabled = False
    core.external_online_learning_allowed = False
    if hasattr(core, "multiscale_basis"):
        raise RuntimeError("Expected disposable uncalibrated owner")
    # Calibrate on lexical TRAIN prompts only. Snapshot covers the same sensory
    # caches in each arm, including the basis (ignored by the one-step arm).
    basis = fit_contrast_basis(core, training)
    anchor = loop.w_projector.clone()
    w, w_sha = load_fit(seed, anchor)
    initial = native.digest(core)
    ticks = 0
    try:
        core.multiscale_basis = basis
        loop.w_projector.copy_(w)
        fixed = native.digest(core)
        legacy.write_line(out, kind="config", base=BASE, seed=seed, source=files, assets=assets,
                          versions=dict(python=platform.python_version(), torch=torch.__version__,
                                        numpy=np.__version__, platform=sys.platform),
                          shape=legacy.SHAPE, vocab=len(ids), eos=core.eos_token_id,
                          max_tokens=legacy.MAX_TOKENS, max_ticks=MAX_TICKS, max_seconds=MAX_SECONDS,
                          policy=legacy.POLICY, threads=torch.get_num_threads(),
                          reference_sha=PINS[seed], anchor=data_sha256(anchor), projector=w_sha,
                          initial=initial, fixed=fixed, max_lag=MAX_LAG, min_energy=MIN_ENERGY,
                          calibration=training, basis=basis.tolist(), basis_sha=data_sha256(basis),
                          cases=[dict(**asdict(c), **meta[c.key]) for c in cases])
        for stage, mode in MODES.items():
            selected = [c for c in cases if stage != "C" or c.pair in CONTROL]
            print(stage, mode, len(selected), flush=True)
            with native.ExternalEvaluationBackupCache() as cache:
                for index, c in enumerate(selected, 1):
                    raw = native.free(core, c, ids, cache, query_mode=mode, record_cue=True,
                                      max_tokens=legacy.MAX_TOKENS, **legacy.POLICY)
                    ticks += raw["physical_ticks"]
                    legacy.write_line(out, kind="free", stage=stage, row=raw)
                    if index % 20 == 0:
                        print(stage, index, "ticks", ticks, flush=True)
                    if ticks > MAX_TICKS or time.monotonic()-started > MAX_SECONDS:
                        raise TimeoutError("Diagnostic budget exhausted")
            after = native.digest(core)
            native.check_vocab(core, ids)
            if after != fixed or data_sha256(loop.w_projector) != w_sha:
                raise RuntimeError("State drift during paired evaluation")
            legacy.write_line(out, kind="restore", stage=stage, ticks=ticks,
                              state=after, projector=data_sha256(loop.w_projector))
    finally:
        loop.w_projector.copy_(anchor)
        del core.multiscale_basis
    restored = native.digest(core)
    if restored != initial or source() != files:
        raise RuntimeError("Final rollback or source check failed")
    legacy.write_line(out, kind="end", ticks=ticks, restored=restored, release_permitted=False,
                      swr_skipped_reason="read_only_free_generation_no_sleep_requested")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=sorted(PINS))
    args = parser.parse_args()
    assets = {k: legacy.sha(args.assets / "data/gpt2" / k) for k in native.LOCAL_ASSET_SHA}
    if assets != native.LOCAL_ASSET_SHA:
        raise ValueError("Wrong GPT-2 BPE assets")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    core = native.ZiwagoPureSynapticDialogueOrganismV14(
        root=args.assets, workers=1, cpu_threads=1, seed=args.seed, cortical_shape=legacy.SHAPE,
        speech_representation="coincidence", collect_telemetry=False)
    try:
        with (args.out / "trace.jsonl").open("x", encoding="utf-8") as out:
            run(core, args.seed, out, assets)
    finally:
        core.close()
    print("trace.jsonl", legacy.sha(args.out / "trace.jsonl"))


if __name__ == "__main__":
    main()
