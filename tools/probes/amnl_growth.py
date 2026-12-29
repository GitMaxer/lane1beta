"""Isolated vocabulary growth, paired no-growth control and restore test."""

import argparse
import json
from pathlib import Path

import torch

from tools.probes.amnl_flat import (
    STAGES,
    cosine,
    create,
    generate,
    load_codec,
    training,
)
from tools.probes.amnl_lattice import digest, discover
from tools.probes.amnl_panel import SEEDS, corpus

OLD = (("amber fox", "red"), ("silver fox", "blue"))
NEW = (("winter rain", "red"), ("summer rain", "blue"))
MODE = "consistent"


def assess(core, examples):
    """Only score the desired continuation after free generation."""
    rows = []
    for prompt, target in examples:
        out, obs = generate(core, prompt, MODE)
        logits = obs["decoder"]
        col = core.spiking_language_loop.token_to_col[core.encode_text(target)[0]]
        out.update(
            target=target,
            exact=out["raw_hex"] == target.encode().hex()
            and out["finish"] == "learned_eos",
            first_rank=None
            if logits is None
            else int((logits > logits[col]).sum()) + 1,
            first_margin=None
            if logits is None
            else float(
                logits[col] - torch.cat([logits[:col], logits[col + 1 :]]).max()
            ),
        )
        rows.append(out)
    return rows


def evidence(core, lex, candidate):
    # Every cue is a substring of a training document, including the negative controls.
    exposures = []
    observations = {}
    for prefix in ("", "see ", "not see "):
        for phrase in ("amber fox", "silver fox"):
            prompt = prefix + phrase
            if not any(prompt.encode() in raw for raw in corpus()):
                raise ValueError("not a train cue")
            row, obs = generate(core, prompt, MODE, 1)
            exposures.append(row)
            observations[prefix, phrase] = obs
    result = {}
    for stage in STAGES:
        within = [
            cosine(
                observations["", "amber fox"][stage],
                observations[p, "amber fox"][stage],
            )
            for p in ("see ", "not see ")
        ]
        against = [
            cosine(
                observations[p, "amber fox"][stage],
                observations[p, "silver fox"][stage],
            )
            for p in ("", "see ", "not see ")
        ]
        accepted = lex.qualify(candidate, within, against) is not lex
        result[stage] = {"within": within, "against": against, "passes": accepted}
    return {
        "stages": result,
        "accepted": all(result[k]["passes"] for k in ("ca3", "mesh")),
        "train_probes": exposures,
    }


def stamp(core):
    loop = core.spiking_language_loop
    return {
        "clock": int(core.chemistry.tick),
        "mapping": core.tokenizer_sha256,
        "codec": core.external_codec.fingerprint,
        "projector": digest(loop.w_projector.detach().numpy().tobytes()),
        "columns": digest(json.dumps(loop.token_ids).encode()),
    }


def grow(core, lex):
    core.install(lex)
    report = {"old_training": training(core, OLD * 2, MODE)}
    candidate = next(c for c in discover(corpus()) if c.raw == b"amber fox")
    if len(lex.encode(candidate.raw)) < 2:
        raise ValueError("candidate already active")
    report.update(
        candidate={**vars(candidate), "raw": candidate.raw.decode()},
        gate=evidence(core, lex, candidate),
    )
    report["before"] = assess(core, OLD)
    saved = core.export_runtime_state()
    old_state = stamp(core)
    report["before_state"] = old_state
    previous_codes = core.spiking_language_loop.w_projector.clone()
    pins = [lex.freeze(x.encode()) for x, y in OLD]
    # The forced arm is explicitly counterfactual, even when a gate rejects it.
    trial = lex.extend([candidate])
    if not all(
        trial.replay(pin) == x.encode() for pin, (x, _) in zip(pins, OLD, strict=True)
    ):
        raise ValueError("failed old stream")
    report["routes"] = [
        {"prompt": x, "old": p.ids, "new": trial.encode(x.encode())}
        for p, (x, _) in zip(pins, OLD, strict=True)
    ]
    core.install(trial)
    loop = core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    report["forced_state"] = stamp(core)
    report["max_old_column_drift"] = float(
        (previous_codes - loop.w_projector[:, : previous_codes.shape[1]]).abs().max()
    )
    report["forced"] = assess(core, OLD)
    report["new_training"] = training(core, NEW, MODE)
    report["after_new"] = assess(core, OLD)
    report["new_recall"] = assess(core, NEW)
    # Discard the trial including its mapping and projector, then verify the old run.
    core.load_runtime_state(saved, remove_missing_attributes=True)
    core.external_codec = lex
    core.install(lex)
    report["restored_state"] = stamp(core)
    restored = assess(core, OLD)
    if old_state != report["restored_state"] or report["before"] != restored:
        raise ValueError("rollback changed old state or free behavior")
    report["control_training"] = training(core, NEW, MODE)
    report["control"] = assess(core, OLD)
    if report["control_training"]["ticks"] != report["new_training"]["ticks"]:
        raise ValueError("post-growth time mismatch")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    codec = load_codec(args.folder, "amnl")
    for seed in SEEDS:
        with create(args.root, seed) as core:
            result = grow(core, codec)
        result["seed"] = seed
        (args.folder / f"growth-{seed}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1) + "\n"
        )
        print(
            seed, result["gate"]["accepted"], result["max_old_column_drift"], flush=True
        )
