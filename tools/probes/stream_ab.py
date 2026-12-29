"""Native Flat after streaming unpaired fragments through the operator learner."""
from __future__ import annotations

import argparse
from collections import Counter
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
from tools.probes import operator_ab as paired, reciprocal_ab as prev
from tools.probes import multiscale_ab as prior, successor_ab as legacy
from tools.probes import native_full_vocab_retention as native
from ziwago.cognition.language.multiscale import fit_contrast_basis
from ziwago.cognition.language.reciprocal import fit_head_context
from ziwago.cognition.language.signed import MIN_DRIVE
from ziwago.organism.trainer_handoff import data_sha256


BASE = "aa8667b6c01db7b0f6882fbe0485e7611fdf6e4a"
SENTINELS = {"unseen", "idiom"}
CONTROLS = SENTINELS | {"foil"}
NEW = (
    ("insert", "pencil", "bike", "by no means even slightly {other} but clearly {own}"),
    ("late", "coat", "towel", "{other} or {own} but by no means {other}"),
    ("foil", "shelf", "ball", "by all means {own} and is by no means {other}"),
    ("novel", "table", "hat", "in no way {other} but clearly {own}"),
)
INNER = ("The desk is near a lamp that is by no means {a} but clearly {b}, "
         "and is not {b} but {a}.")


def script(seed, *, shuffle_feedback=False):
    """Mix descriptions, facts and distractors. Only raw text reaches Flat."""
    rng = random.Random(seed)
    operators = ("not", "really", "never", "indeed", "anything but", "nothing but",
                 "far from", "clearly", "dax", "wug", "by no means", "by all means")
    colors = ("orange", "purple")
    nouns = ("cloth", "bead", "lantern", "basket")
    modifiers = ("", "actually ", "certainly ", "probably ")
    noise = ("Music plays nearby.", "Is the banner purple?", "The banner is orange and purple.")
    units, paired_control = ["The banner is slightly orange."], []
    for r in range(len(operators)):
        first, later, pairs = [], [], {}
        for i, noun in enumerate(nouns):
            j = (r+3*i) % len(operators)
            color = (i+j//2) % 2
            value = color if j%2 else 1-color
            if shuffle_feedback and i in (1,2):
                value = 1-value
            claim = f"The {noun} is {modifiers[i]}{operators[j]} {colors[color]}."
            fact = f"The {noun} is {colors[value]}."
            backward = (r+i//2) % 2
            first.append(fact if backward else claim)
            later.append(claim if backward else fact)
            pairs[later[-1]] = (claim, fact)
        rng.shuffle(first)
        rng.shuffle(later)
        units.extend([*first, noise[r%3], *later])
        paired_control.extend(pairs[t] for t in later)
        if r == 0:
            units.append("The banner is purple.")  # stale
    units.extend(["The banner is slightly orange.", "The banner is almost purple.",
                  "The banner is purple.", "The banner is purple."])
    return " ".join(units), paired_control


def widths(seed, text):
    rng = random.Random(1000+seed)
    remaining = len(text)
    while remaining:
        size = min(remaining, rng.randint(1,43))
        remaining -= size
        yield size


def train(core, stage, seed, out):
    text, aligned = script(seed, shuffle_feedback=stage == "D")
    delay = 1 if stage == "C" else 8
    core.learning_enabled = core.online_learning_enabled = True
    core.configure_online_learning(enabled=True)
    try:
        if stage in ("A", "E"):
            pairs = paired.experience() if stage == "A" else aligned
            for i,(statement, observation) in enumerate(pairs):
                receipt = core.observe_operator_pair(statement, observation)
                legacy.write_line(out, kind="learn", stage=stage, index=i, statement=statement,
                                  observation=observation, receipt=receipt)
            return
        start = 0
        for size in widths(seed, text):
            chunk = text[start:start+size]
            start += size
            receipt = core.observe_operator_stream(chunk, final=start==len(text), max_delay=delay)
            legacy.write_line(out, kind="chunk", stage=stage, text=chunk, receipt=receipt)
        if hasattr(core, "external_operator_stream"):
            raise RuntimeError("Dangling stream")
    finally:
        core.configure_online_learning(enabled=False)
        core.learning_enabled = core.online_learning_enabled = False


def build_panel(core):
    cases, meta, calibration, heads = paired.build_panel(core)
    for assignment in range(2):
        a,b = native.COLORS["A"][::1-2*assignment]
        for family,left,right,form in (*NEW, ("embedded","desk","lamp",None)):
            if form is None:
                scene = INNER.format(a=a, b=b)
                prefixes = (scene.rsplit(" "+a, 1)[0], scene.split(" "+b)[0])
            else:
                first = f"The {left} is "
                second = f" and the {right} is "
                given = first + form.format(own=a, other=b) + second
                scene = given + form.format(own=b, other=a) + "."
                start = form.split("{own}")[0]
                prefixes = (first+start.format(other=b), given+start.format(other=a))
            for role, obj in enumerate((left, right)):
                color = (a,b)[role]
                prompt = scene+f" Give the color of the {obj}."
                key = f"{family}-0-{assignment}-{role}"
                raw = core.encode_text(prompt)
                ids = core.clause_content_ids(raw)
                target, = core.encode_text(color)
                mark = len(core.clause_content_ids(core.encode_text(prefixes[role])))
                gap = mark-ids.index(ids[-1])-1
                if ids[:-1].count(ids[-1]) != 1 or ids[mark] != target or not 0 <= gap < 8:
                    raise ValueError(f"Bad position for {key}")
                cases.append(native.Case(key, family, "heldout", "role", prompt, target,
                                         color, family+"-0", assignment, role))
                meta[key] = dict(raw_ids=raw, content_ids=ids, gap=gap, repeat=False)
    if len(cases) != len(meta) or len({c.prompt for c in cases}) != 116:
        raise ValueError("Panel mismatch")
    for c in cases[96:]:
        twin = f"{c.pair}-{1-c.assignment}-{c.role}"
        if Counter(meta[c.key]["raw_ids"]) != Counter(meta[twin]["raw_ids"]):
            raise ValueError(f"Unbalanced assignment for {c.key}")
    return cases, meta, calibration, heads


def source():
    info = paired.source()
    info["files"][Path(__file__).resolve().relative_to(ROOT).as_posix()] = legacy.sha(Path(__file__))
    return info


@torch.no_grad()
def run(core, seed, out, assets):
    started = time.monotonic()
    files = source()
    cases, meta, training, heads = build_panel(core)
    # Warm the tokenizer before taking the before-image. Its cache is state.
    for pair in paired.experience():
        for text in pair:
            core.encode_text(text)
    for text in script(seed)[0].split("."):
        for sentence in text.split("?"):
            if sentence.strip():
                core.encode_text(sentence.strip())
    ids = tuple(range(native.VOCAB_SIZE))
    if set(core._id_to_token_raw) != set(ids) or core.eos_token_id != 50256:
        raise RuntimeError("Unexpected vocabulary")
    loop = core.spiking_language_loop
    loop.ensure_tokens(ids)
    native.check_vocab(core, ids)
    core.learning_enabled = core.life.learning_enabled = loop.learning_enabled = False
    core.online_learning_enabled = core.dialogue_writes_enabled = False
    core.external_online_learning_allowed = False
    if any(hasattr(core, k) for k in ("reciprocal_context", "multiscale_basis", "operator_memory")):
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
        aligned_digest = None
        for stage in "ABCDE":
            if stage == "A":
                selected = [c for c in cases[:96] if c.family in SENTINELS] + cases[96:]
            elif stage == "B":
                selected = cases
            else:
                selected = [c for c in cases if c.family in CONTROLS]
            train(core, stage, seed, out)
            learned = native.digest(core)
            memory = getattr(core, "operator_memory", None)
            if stage == "B":
                aligned_digest = learned
            if stage == "E" and learned != aligned_digest:
                raise RuntimeError("Stream differed from the matched paired control")
            legacy.write_line(out, kind="freeze", stage=stage, state=learned,
                              memory=memory, memory_sha=data_sha256(memory))
            print(stage, "induced", len(selected), flush=True)
            with native.ExternalEvaluationBackupCache() as cache:
                for index, c in enumerate(selected, 1):
                    raw = native.free(core, c, ids, cache, query_mode="induced", record_cue=True,
                                      max_tokens=legacy.MAX_TOKENS, **legacy.POLICY)
                    ticks += raw["physical_ticks"]
                    legacy.write_line(out, kind="free", stage=stage, row=raw)
                    if index % 12 == 0:
                        print(stage, index, "ticks", ticks, flush=True)
                    if ticks > prior.MAX_TICKS or time.monotonic()-started > prior.MAX_SECONDS:
                        raise TimeoutError("Diagnostic budget exhausted")
            after = native.digest(core)
            native.check_vocab(core, ids)
            if after != learned or data_sha256(loop.w_projector) != w_sha:
                raise RuntimeError("State drift")
            if memory is not None:
                del core.operator_memory
            if native.digest(core) != fixed:
                raise RuntimeError("Training changed unrelated state")
            legacy.write_line(out, kind="restore", stage=stage, ticks=ticks, state=after,
                              cleared=fixed, projector=data_sha256(loop.w_projector))
    finally:
        loop.w_projector.copy_(anchor)
        del core.multiscale_basis, core.reciprocal_context
        if hasattr(core, "operator_memory"):
            del core.operator_memory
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
