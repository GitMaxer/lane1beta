"""Native fixed-projector comparison of forward and reciprocal role binding."""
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
from tools.probes import multiscale_ab as prior, successor_ab as legacy
from tools.probes import native_full_vocab_retention as native
from ziwago.cognition.language.multiscale import fit_contrast_basis
from ziwago.cognition.language.reciprocal import (
    HEAD_GAIN, CONTACT_GAIN, MIN_CYCLE, MIN_KEY, fit_head_context,
)
from ziwago.organism.trainer_handoff import data_sha256

BASE = "5eddb86253ddbf0c96b27a43aa41c9a832975a16"
OLD = {"R-heldout-0", "gap-0", "gap-1", "mixed-17", "limit-88", "lure-00", "palette-23"}
MODES = {"A": "multiscale", "B": "reciprocal", "C": "reciprocal_shift", "D": "reciprocal_past"}
CONTROL = {"lure-00", "before-1", "double-0"}
# Braces identify evaluation annotations only. No template or role metadata
# is made available to either the sensory operator or free generation.
DESIGNS = (
    ("before", "before-0", ("bottle", "bag"), ("near a {other} cup but clearly {own}",)*2),
    ("before", "before-1", ("chair", "table"), ("next to the {other} box and visibly {own}",)*2),
    ("fixed", "fixed-0", ("mirror", "clock"), ("beside a yellow lamp but clearly {own}",)*2),
    ("double", "double-0", ("ticket", "jacket"),
     ("near a {other} bag and a {other} book but clearly {own}",)*2),
    ("after", "after-0", ("plate", "glass"), ("{own} and near a {other} bowl",)*2),
    ("order", "order-0", ("bowl", "pillow"),
     ("beside a {other} chair but clearly {own}", "{own} and beside a {other} chair")),
    ("negative", "negative-0", ("window", "blanket"), ("not {other} but clearly {own}",)*2),
    ("nested", "nested-0", ("painting", "clock"),
     ("near a bench that is {other} but is itself {own}",)*2),
)


def build_panel(core):
    reference = legacy.panel(core)
    cases, meta, calibration = prior.build_panel(core, reference)
    heads = [c.prompt for c in reference if c.split == "train" and c.contrast == "role"]
    cases = [c for c in cases if c.contrast == "lexical" or c.pair in OLD]
    meta = {c.key: dict(meta[c.key], archived=True) for c in cases}
    for family, pair, objects, forms in DESIGNS:
        for assignment in range(2):
            colors = native.COLORS["A"][::1-2*assignment]
            clauses, gaps = [], []
            for i, form in enumerate(forms):
                prefix = form.split("{own}")[0].format(other=colors[1-i])
                gaps.append(len(core.clause_content_ids(core.encode_text(prefix))))
                material = form.format(own=colors[i], other=colors[1-i])
                clauses.append(f"the {objects[i]} is {material}")
            scene = clauses[0][0].upper()+clauses[0][1:]+" and "+clauses[1]+"."
            for role, obj in enumerate(objects):
                prompt = f"{scene} Give the color of the {obj}."
                key = f"{pair}-{assignment}-{role}"
                target, = core.encode_text(colors[role])
                cases.append(native.Case(key, family, "heldout", "role", prompt, target,
                                         colors[role], pair, assignment, role))
                ids = core.clause_content_ids(core.encode_text(prompt))
                meta[key] = dict(gap=gaps[role], content_ids=ids, archived=False)
    if len(meta) != len(cases) or len({c.prompt for c in cases}) != 64:
        raise ValueError("Panel collision")
    for c in cases:
        m = meta[c.key]
        m["raw_ids"] = core.encode_text(c.prompt)
        if c.contrast == "role":
            ids = m["content_ids"]
            if (ids[:-1].count(ids[-1]) != 1 or len(ids) > 64 or
                    ids[ids.index(ids[-1])+m["gap"]+1] != c.target):
                raise ValueError(f"Bad position or key for {c.key}")
    return cases, meta, calibration, heads


def source():
    info = prior.source()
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
                          params=dict(head=HEAD_GAIN, contact=CONTACT_GAIN, cycle=MIN_CYCLE,
                                      key=MIN_KEY, lag=prior.MAX_LAG, energy=prior.MIN_ENERGY),
                          cases=[dict(**asdict(c), **meta[c.key]) for c in cases])
        for stage, mode in MODES.items():
            selected = [c for c in cases if stage in ("A","B") or c.pair in CONTROL]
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
