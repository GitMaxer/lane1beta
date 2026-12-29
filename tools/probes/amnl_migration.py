"""Factor the effects of projector renormalization and resegmentation in scratch Flat."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from tools.probes.amnl_flat import create, load_codec, training
from tools.probes.amnl_growth import MODE, NEW, OLD, assess, stamp
from tools.probes.amnl_lattice import discover
from tools.probes.amnl_panel import SEEDS, corpus


def preserve_append(core, trial):
    """Stage growth on a disposable instance. Keep the entire output space live."""
    loop = core.spiking_language_loop
    old_ids = tuple(loop.token_ids)
    old = loop.w_projector.detach().clone()
    core.install(trial)
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    if tuple(loop.token_ids[: len(old_ids)]) != old_ids:
        raise ValueError("SLL column reordering")
    # ensure_tokens renormalizes every existing column. Undo only that side
    # effect of append, before any presentation, optimizer or biological tick.
    with torch.no_grad():
        loop.w_projector[:, : len(old_ids)].copy_(old)
    drift = float((loop.w_projector[:, : len(old_ids)] - old).abs().max())
    if drift or len(loop.token_ids) != len(trial.units) + 1:
        raise ValueError("invalid staged projector")
    return drift


@contextmanager
def input_epoch(core, previous):
    """Explicit historical input replay. No prompt lookup, output mask or answer key."""
    current = core.external_codec
    if current.dumps(len(previous.units)) != previous.dumps():
        raise ValueError("foreign input epoch")
    core.external_codec = previous
    try:
        yield
    finally:
        core.external_codec = current


def behavioral(rows):
    return [(x["raw_hex"], x["finish"]) for x in rows]


def compare(core, lex, reference):
    core.install(lex)
    training(core, OLD * 2, MODE)
    before = assess(core, OLD)
    if reference["before_state"] != stamp(core) or before != reference["before"]:
        raise ValueError("different pre-growth starting point")
    candidate = next(c for c in discover(corpus()) if c.raw == b"amber fox")
    trial = lex.extend([candidate])
    drift = preserve_append(core, trial)
    expanded = assess(core, OLD)
    with input_epoch(core, lex):
        replay = assess(core, OLD)
    if core.external_codec is not trial:
        raise ValueError("failed to restore active vocabulary")
    receipt = training(core, NEW, MODE)
    if receipt["ticks"] != reference["control_training"]["ticks"]:
        raise ValueError("different continued training budget")
    after = assess(core, OLD)
    with input_epoch(core, lex):
        after_replay = assess(core, OLD)
    return {
        "max_old_column_drift": drift,
        "columns": len(core.spiking_language_loop.token_ids),
        "after_append": expanded,
        "old_route": replay,
        "continued": receipt,
        "after_new": after,
        "after_new_old_route": after_replay,
        "same_old_answers": behavioral(before) == behavioral(replay),
        "same_as_control": behavioral(reference["control"]) == behavioral(after_replay),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    codec = load_codec(args.folder, "amnl")
    for seed in SEEDS:
        reference = json.loads((args.folder / f"growth-{seed}.json").read_bytes())
        with create(args.root, seed) as core:
            result = compare(core, codec, reference)
        result["seed"] = seed
        (args.folder / f"migration-{seed}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1) + "\n"
        )
        print(seed, result["same_old_answers"], result["same_as_control"], flush=True)
