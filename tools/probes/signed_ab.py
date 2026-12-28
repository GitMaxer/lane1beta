"""Native signed-association A/B. Reuse the archived projector without fitting."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import reciprocal_ab as prev, multiscale_ab as prior, successor_ab as legacy
from tools.probes import native_full_vocab_retention as native
from ziwago.cognition.language.multiscale import fit_contrast_basis
from ziwago.cognition.language.reciprocal import fit_head_context
from ziwago.cognition.language.signed import MIN_DRIVE
from ziwago.organism.trainer_handoff import data_sha256

BASE = "ca681ad1ef3668cc7cce9007b097f15ae918ed7f"
MODES = {"A": "reciprocal", "B": "signed", "C": "signed_unsigned",
         "D": "signed_flat", "E": "signed_erase"}
OLD = {"negative-0", "nested-0", "lure-00", "gap-0", "order-0", "limit-88", "palette-23"}
CROSS = {"negative-0", "nested-0", "cancel-0", "joint-0"}
CONTROLS = {"C": CROSS, "D": CROSS, "E": {"negative-0", "cancel-0"}}
# Braces mark the evaluated occurrence in the diagnostic only.
PARALLEL = (
    ("delayed", "bottle", "bag", "not even slightly {other} but clearly {own}"),
    ("trailing", "clock", "mirror", "{own} and not {other}"),
    ("cancel", "glass", "plate", "{other} or {own} but not {other}"),
    ("idiom", "book", "box", "anything but {other} and is clearly {own}"),
)
# Ask about the outer and inner object in the same scene.
EMBEDDED = (
    ("child", "desk", "lamp", "The desk is beside a lamp that is {b} but is itself {a}."),
    ("comma", "ticket", "jacket", "The ticket is near a jacket, which is {b}, and is itself {a}."),
    ("joint", "bowl", "pillow",
     "The bowl is near a pillow that is not {x} but {b}, and is not {y} but {a}."),
    ("deep", "table", "clock", "The table, which is near the clock that is {b}, is {a}."),
)


def build_panel(core):
    cases, meta, calibration, heads = prev.build_panel(core)
    cases = [c for c in cases if c.contrast == "lexical" or c.pair in OLD]
    meta = {c.key: dict(meta[c.key], repeat=True) for c in cases}

    def add(family, objects, assignment, colors, scene, prefixes):
        pair = family+"-0"
        for role, obj in enumerate(objects):
            prompt = f"{scene} Give the color of the {obj}."
            key = f"{pair}-{assignment}-{role}"
            raw = core.encode_text(prompt)
            ids = core.clause_content_ids(raw)
            target, = core.encode_text(colors[role])
            mark = len(core.clause_content_ids(core.encode_text(prefixes[role])))
            gap = mark-ids.index(ids[-1])-1
            cases.append(native.Case(key, family, "heldout", "role", prompt, target,
                                     colors[role], pair, assignment, role))
            meta[key] = dict(raw_ids=raw, content_ids=ids, gap=gap, repeat=False)

    for assignment in range(2):
        colors = native.COLORS["A"][::1-2*assignment]
        for family, left, right, form in PARALLEL:
            scene, prefixes = "", []
            for i, obj in enumerate((left, right)):
                intro = ("The " if i == 0 else " and the ")+obj+" is "
                body = form.format(own=colors[i], other=colors[1-i])
                prefixes.append(scene+intro+form.split("{own}")[0].format(other=colors[1-i]))
                scene += intro+body
            add(family, (left,right), assignment, colors, scene+".", prefixes)
        for family, left, right, form in EMBEDDED:
            palette = dict(a=colors[0], b=colors[1], x=colors[0], y=colors[1])
            prefixes = [form.split(marker)[0].format(**palette) for marker in ("{a}", "{b}")]
            add(family, (left,right), assignment, colors, form.format(**palette), prefixes)
    if len(cases) != len(meta) or len({c.prompt for c in cases}) != 64:
        raise ValueError("Panel collision")
    for c in cases:
        m = meta[c.key]
        if c.contrast == "role":
            ids = m["content_ids"]
            if (ids[:-1].count(ids[-1]) != 1 or len(ids) > 64 or not 0 <= m["gap"] <= 8
                    or ids[ids.index(ids[-1])+m["gap"]+1] != c.target):
                raise ValueError(f"Bad position or key for {c.key}")
    return cases, meta, calibration, heads


def source():
    info = prev.source()
    info["files"][Path(__file__).resolve().relative_to(ROOT).as_posix()] = legacy.sha(Path(__file__))
    return info


@torch.no_grad()
def run(core, seed, out, assets):
    started = time.monotonic()
    files = source()
    cases, meta, training, heads = build_panel(core)
    ids = tuple(range(native.VOCAB_SIZE))
    if set(core._id_to_token_raw) != set(ids) or core.eos_token_id != 50256:
        raise RuntimeError("Unexpected vocabulary")
    loop = core.spiking_language_loop
    loop.ensure_tokens(ids)
    native.check_vocab(core, ids)
    core.learning_enabled = core.life.learning_enabled = loop.learning_enabled = False
    core.online_learning_enabled = core.dialogue_writes_enabled = False
    core.external_online_learning_allowed = False
    if hasattr(core, "reciprocal_context") or hasattr(core, "multiscale_basis"):
        raise RuntimeError("Expected disposable owner")
    basis = fit_contrast_basis(core, training)
    context = fit_head_context(core, heads)
    anchor = loop.w_projector.clone()
    w, w_sha = prior.load_fit(seed, anchor)
    initial = native.digest(core)
    ticks = 0
    try:
        core.multiscale_basis, core.reciprocal_context = basis, context
        loop.w_projector.copy_(w)
        fixed = native.digest(core)
        legacy.write_line(out, kind="config", base=BASE, seed=seed, source=files, assets=assets,
                          versions=dict(python=platform.python_version(), torch=torch.__version__,
                                        numpy=np.__version__, platform=sys.platform),
                          shape=legacy.SHAPE, vocab=len(ids), eos=core.eos_token_id,
                          max_tokens=legacy.MAX_TOKENS, max_ticks=prior.MAX_TICKS,
                          max_seconds=prior.MAX_SECONDS, policy=legacy.POLICY,
                          threads=torch.get_num_threads(), reference_sha=prior.PINS[seed],
                          anchor=data_sha256(anchor), projector=w_sha, initial=initial, fixed=fixed,
                          calibration=training, basis=basis.tolist(), basis_sha=data_sha256(basis),
                          head_prompts=heads, context=context.tolist(), context_sha=data_sha256(context),
                          params=dict(head=prev.HEAD_GAIN, contact=prev.CONTACT_GAIN,
                                      cycle=prev.MIN_CYCLE, key=prev.MIN_KEY, lag=prior.MAX_LAG,
                                      energy=prior.MIN_ENERGY, drive=MIN_DRIVE, degree=4),
                          cases=[dict(**asdict(c), **meta[c.key]) for c in cases])
        for stage, mode in MODES.items():
            selected = [c for c in cases if stage not in CONTROLS or c.pair in CONTROLS[stage]]
            print(stage, mode, len(selected), flush=True)
            with native.ExternalEvaluationBackupCache() as cache:
                for index, c in enumerate(selected, 1):
                    raw = native.free(core, c, ids, cache, query_mode=mode, record_cue=True,
                                      max_tokens=legacy.MAX_TOKENS, **legacy.POLICY)
                    ticks += raw["physical_ticks"]
                    legacy.write_line(out, kind="free", stage=stage, row=raw)
                    if index % 12 == 0:
                        print(stage, index, "ticks", ticks, flush=True)
                    if ticks > prior.MAX_TICKS or time.monotonic()-started > prior.MAX_SECONDS:
                        raise TimeoutError("Diagnostic budget exhausted")
            after = native.digest(core)
            native.check_vocab(core, ids)
            if after != fixed or data_sha256(loop.w_projector) != w_sha:
                raise RuntimeError("State drift")
            legacy.write_line(out, kind="restore", stage=stage, ticks=ticks,
                              state=after, projector=data_sha256(loop.w_projector))
    finally:
        loop.w_projector.copy_(anchor)
        del core.multiscale_basis, core.reciprocal_context
    restored = native.digest(core)
    if restored != initial or source() != files:
        raise RuntimeError("Rollback failed or source changed")
    legacy.write_line(out, kind="end", ticks=ticks, restored=restored, release_permitted=False,
                      swr_skipped_reason="read_only_free_generation_no_sleep_requested")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=sorted(prior.PINS))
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
