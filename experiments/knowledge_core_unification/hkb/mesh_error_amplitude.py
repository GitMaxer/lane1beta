"""HKB-09: causal amplitude check on the first held form of owner 12901."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .contract import require
from .mesh_benchmark import _rows, _scores, _split
from .mesh_capture import CUT, MODES, TICKS, capture, digest, disposable_flat
from .mesh_error import ACTIONS, ErrorAttention, _sample
from .mesh_error_benchmark import _audit, _compact_gate, _guard_audit, _live, _loss_table
from .mesh_error_capture import corpus, load
from .mesh_memory import MeshMemory

SEED = 12901
SCALES = (0.75, 1.25)


def _select(reference, owner, cues, array):
    """Match the whole unscaled encoding run before selecting or scaling cues."""
    require(reference["seed"] == SEED and reference["owner"] == owner, "owner drift")
    first = []
    held = 0
    for cue, w in zip(cues, reference["witnesses"][::2], strict=True):
        part, topic, text, length, vec = cue
        require(
            part == w["partition"] and topic == w["topic"] and length == w["bpe"]
            and sha256(text.encode()).hexdigest() == w["prompt_sha"]
            and digest(array(vec)) == w["cue_sha"],
            "unscaled input mismatch",
        )
        if part == "test":
            if held % 2 == 0:
                first.append(cue)
            held += 1
    require(held == 16 and len({c[1] for c in first}) == 8, "eight held topics")
    return [(*c[:-1], c[-1] * scale) for scale in SCALES for c in first]


def _effects(loss, actions, reference):
    """Score both choices on the same physical trial, holding the new values fixed."""
    i = np.arange(len(actions))
    selected = loss[i, actions]
    original = loss[i, reference]
    changed = actions != reference
    best_extra = loss[:, 1:].min(1) < loss[:, 0]
    return {
        "actions": {k: int((actions == j).sum()) for j, k in enumerate(ACTIONS)},
        "mean_blocks": float(8 + 8 * np.mean(actions != 0)),
        "changed_action": int(changed.sum()),
        "changed_depth": int(((actions == 0) != (reference == 0)).sum()),
        "changes_helped": int((selected < original).sum()),
        "changes_hurt": int((selected > original).sum()),
        "changes_tied": int((changed & (selected == original)).sum()),
        "benefit_possible": int(best_extra.sum()),
        "useful_extensions": int((selected < loss[:, 0]).sum()),
        "harmful_extensions": int((selected > loss[:, 0]).sum()),
        "missed_extensions": int((best_extra & (actions == 0)).sum()),
    }


def _trial(panel, sources, meta, readers, reference=None):
    reader, guard = readers
    prefix = panel[:, 0, :2].copy()
    inputs = meta["owner"], reader._generation, prefix, sources, meta["probe"]
    outputs, _ = _live(reader, *inputs)
    guarded, _ = _live(guard, *inputs)
    actions = np.array([ACTIONS.index(out.decision.action) for out in outputs])
    frozen = actions if reference is None else reference
    model = reader._model
    estimates = np.stack([
        [model.decode(_sample(z, route))[0] for route in model.routes] for z in prefix
    ])
    truth = panel[:, :, 2:]
    loss = _loss_table(estimates, truth)
    i = np.arange(len(actions))
    selected = estimates[i, actions]
    topics = [w["topic"] for w in meta["witnesses"] if w["partition"] == "test"][::4]
    base = _compact_gate(_audit(outputs, reader, selected, truth, topics))
    del base["cal"]
    return actions, {
        **_effects(loss, actions, frozen),
        "pre_gate": _scores(selected, truth),
        "frozen_action_error": _scores(estimates[i, frozen], truth)["roll"],
        "fixed_error": {
            k: _scores(estimates[:, j], truth)["roll"] for j, k in enumerate(ACTIONS)
        },
        "gate": base,
        "guard": _guard_audit(guard, outputs, guarded, selected, truth, topics),
    }


def run(folder, assets):
    data, meta = load(folder / f"mesh-{SEED}.npz")
    first = _split(data, meta)[0]["test"][::2]
    witnesses = [w for w in meta["witnesses"] if w["partition"] == "test"][::4]
    memory = MeshMemory(meta["owner"], 256, CUT, 5, rms=True)
    gen = memory.revise(_rows(data, meta), expected=memory.generation)
    readers = [
        ErrorAttention(memory, meta["owner"], CUT, expected=gen,
                       conditional_sign=enabled, policy_only=enabled)
        for enabled in (False, True)
    ]
    baseline, report = _trial(first, [w["prompt_sha"] for w in witnesses], meta, readers)
    with disposable_flat(assets, SEED) as (core, torch):
        traces, check = capture(
            core, SEED, torch, replication=(), prompts=corpus,
            select_cues=lambda *args: _select(meta, *args),
        )
    require(
        check["start"] == tuple(meta["start"]) and check["rollback_exact"]
        and check["ticks"] == len(SCALES) * 8 * 2 * TICKS,
        "intervention run mismatch",
    )
    panels = traces.reshape(len(SCALES), 8, 2, TICKS, 256)
    trials = {"1.0": report}
    for j, scale in enumerate(SCALES):
        rows = check["witnesses"][j * 16 : (j + 1) * 16]
        sources = []
        for i, orig in enumerate(witnesses):
            a, b = rows[2 * i : 2 * i + 2]
            require(
                (a["mode"], b["mode"]) == MODES
                and a["cue_sha"] == b["cue_sha"] != orig["cue_sha"]
                and a["prompt_sha"] == b["prompt_sha"] == orig["prompt_sha"],
                "mismatched physical intervention",
            )
            sources.append(a["cue_sha"])
        _, trials[str(scale)] = _trial(
            panels[j, :, :, CUT - 2 :], sources, meta, readers, baseline
        )
    require(memory.generation == gen and all(r.current() for r in readers), "drift")
    return {
        "seed": SEED,
        "matched_owner_and_cues": True,
        "original_mesh_sha": meta["mesh_sha"],
        "intervention_mesh_sha": check["mesh_sha"],
        "new_ticks": check["ticks"],
        "rollback_exact": check["rollback_exact"],
        "silent_ticks": sum(s == 0 for w in check["witnesses"] for s in w["spikes"]),
        "silent_mesh": int(np.all(traces == 0, axis=-1).sum()),
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.traces, args.assets)
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
