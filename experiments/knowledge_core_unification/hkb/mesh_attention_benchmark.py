"""HKB-08. Detached forecasting, matched sensing budgets and intervention checks.

All pre-gate estimates here are diagnostics. Only MeshAttention.capture(...).
advance(...) supplies a runtime read, possibly with no accepted forecast.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .contract import encode, require
from .mesh_attention import (
    BLOCKS,
    MODES,
    VERSION,
    MeshAttention,
    MetabolicState,
    _compose,
    _Cursor,
    _delta,
    _direct,
    _gram,
    _pack,
    _paired,
    _Policy,
    _Sensor,
    _standard_weights,
)
from .mesh_attention_capture import PRIMARY, REPEAT, load
from .mesh_benchmark import _rows, _scores, _split
from .mesh_capture import CUT, digest
from .mesh_dynamics import relative
from .mesh_memory import MeshMemory

BUDGETS = (4, 8, 16, 32, 64)
RANDOM = 32
SHUFFLES = 16


def _curve(policy, paths, prefix, targets, *, order=None, budgets=BUDGETS):
    """The only targets accepted here are the training panel for direct ridge."""
    cursors = [_Cursor(_Sensor(z)) for z in prefix]
    pred, direct, masks = {}, {}, {}
    for budget in budgets:
        pairs, alternatives, indices = [], [], []
        for cursor in cursors:
            cursor.advance(policy, budget, order=order)
            pair, weights = cursor.decode(policy, paths)
            pairs.append(pair)
            alternatives.append(_direct(targets, weights))
            indices.append(tuple(cursor.indices))
        pred[budget] = np.stack(pairs)
        direct[budget] = np.stack(alternatives)
        masks[budget] = indices
    return pred, direct, masks


def _predictions(fit, reader, prefix, seed):
    """No held future received, including in ablations and random controls."""
    targets = fit[:, :, 2:]
    paths, policy = reader._paths, reader._policy
    rng = np.random.default_rng(seed + 317)
    learned = []
    for _ in range(BLOCKS):
        learned.append(policy.choose(learned, (), local=False))
    orders = {
        "fixed": np.arange(BLOCKS),
        "variance": np.argsort(-np.sum(policy.x**2, axis=(0, 2)), kind="stable"),
        "global": learned,
    }
    adaptive, direct, masks = _curve(policy, paths, prefix, targets)
    curves = {"adaptive": adaptive, "direct": direct}
    for key, order in orders.items():
        curves[key] = _curve(policy, paths, prefix, targets, order=order)[0]
    # Random orders are identical for all queries within a replicate.
    random = [
        _curve(policy, paths, prefix, targets, order=rng.permutation(BLOCKS))[0]
        for _ in range(RANDOM)
    ]
    shuffled = []
    raw = _pack(fit[:, 0, :2])
    for _ in range(SHUFFLES):
        perm = rng.permutation(len(fit))
        negative = _Policy(raw, policy.response[np.ix_(perm, perm)])
        shuffled.append(_curve(negative, paths, prefix, targets, budgets=(8,))[0][8])
    reconstruction = _Policy(raw, _gram(fit[:, 0, :2]))
    inputs = _curve(reconstruction, paths, prefix, targets, budgets=(8,))[0][8]
    reference = np.stack([path.predict(prefix) for path in paths], axis=1)
    for curve in (adaptive, *(curves[k] for k in orders)):
        require(
            np.allclose(curve[64], reference, rtol=0.0, atol=1e-10),
            "full read mismatch",
        )
    controls = {
        "inputs_only_8": inputs,
        "hkb07_rms": reference,
        "mean": np.broadcast_to(targets.mean(0), reference.shape),
        "persistence": np.broadcast_to(prefix[:, None, 1:2], reference.shape),
    }
    return curves, controls, masks, random, shuffled, orders


def _distribution(predictions, truth, score):
    errors = [relative(p, truth) for p in predictions]
    return {
        "n": len(errors),
        "mean": float(np.mean(errors)),
        "min": min(errors),
        "max": max(errors),
        "beat_adaptive": sum(e < score for e in errors),
    }


def _evaluate(fit, reader, prefix, truth, seed):
    curves, controls, masks, random, shuffled, orders = _predictions(
        fit, reader, prefix, seed
    )
    scores = {}
    for b in BUDGETS:
        errors = {k: relative(v[b], truth) for k, v in curves.items()}
        draws = _distribution([p[b] for p in random], truth, errors["adaptive"])
        scores[str(b)] = {
            **errors,
            "random": draws,
            "distinct_sets": len({tuple(sorted(x)) for x in masks[b]}),
            "distinct_orders": len(set(masks[b])),
        }
    primary = scores["8"]
    best = min((primary[k], k) for k in orders)
    best = min(best, (primary["random"]["mean"], "random_mean"))
    require(best[0] > 0.0, "degenerate primary baseline")
    delta = 1.0 - primary["adaptive"] / best[0]
    a = curves["adaptive"][8]
    changed = [len(set(v) - set(orders["global"][:8])) for v in masks[8]]
    # Per-pair losses allow matched comparisons without treating the two
    # branches or the 5x256 components as independent experimental units.
    per_pair = {
        k: [relative(p, y) for p, y in zip(v[8], truth, strict=True)]
        for k, v in curves.items()
    }
    detailed = {k: _scores(v, truth) for k, v in controls.items()}
    detailed.update({f"{k}_8": _scores(v[8], truth) for k, v in curves.items()})
    return (
        {
            "primary": {
                "best": best[1],
                "reduction": delta,
                "pass": delta >= 0.05,
                "changed_vs_global": changed,
                "masks": masks[8],
            },
            "per_pair": per_pair,
            "curve": scores,
            "detail": detailed,
            "shuffled_8": _distribution(shuffled, truth, primary["adaptive"]),
            "step_errors": [relative(a[:, :, t], truth[:, :, t]) for t in range(5)],
            "effect_fraction": float(
                np.linalg.norm(truth[:, 0] - truth[:, 1]) / np.linalg.norm(truth)
            ),
        },
        curves["adaptive"],
        masks,
        orders,
    )


def _effect_curve(reader, prefix, targets, *, order=None):
    """Same acquired blocks in both modes and in the two standardized controls."""
    curves = {"paired": [], "no_clip": [], "standard_direct": []}
    policy = reader._policy
    masks = []
    for z in prefix:
        cursor = _Cursor(_Sensor(z))
        cursor.advance(policy, 8, order=order)
        masks.append(tuple(cursor.indices))
        pair, _ = cursor.decode(policy, reader._paths)
        for key in ("paired", "no_clip"):
            w = _standard_weights(policy, cursor, clip=key == "paired")
            curves[key].append(_compose(pair, reader._effect, w))
            if key == "paired":
                curves["standard_direct"].append(_direct(targets, w))
    return {k: np.stack(v) for k, v in curves.items()}, masks


def _secondary(memory, meta, fit, prefix, truth, primary, masks, orders):
    seed = meta["seed"]
    owner = meta["owner"]
    reader = MeshAttention(memory, owner, CUT, expected=memory.generation, paired=True)
    targets = fit[:, :, 2:]
    curves, selected = _effect_curve(reader, prefix, targets)
    require(
        selected == masks and np.array_equal(curves["paired"][:, 1], primary[:, 1]),
        "changed budget, mask or reference branch",
    )
    for key, order in orders.items():
        curves[key] = _effect_curve(reader, prefix, targets, order=order)[0]["paired"]
    rng = np.random.default_rng(seed + 317)
    draws = [
        _effect_curve(reader, prefix, targets, order=rng.permutation(BLOCKS))[0][
            "paired"
        ]
        for _ in range(RANDOM)
    ]
    scores = {k: _scores(v, truth) for k, v in curves.items()}
    for key in ("paired", "standard_direct"):
        require(
            np.allclose(
                _delta(curves[key]), _delta(curves["paired"]), rtol=0.0, atol=1e-10
            ),
            "inconsistent contrast",
        )
    base = _scores(primary, truth)
    reductions = {
        k: 1.0 - scores["paired"][k] / base[k]
        for k in ("roll", "effect_error")
        if base[k] not in (0.0, None)
    }
    admitted = []
    status = Counter()
    state = MetabolicState(**meta["probe"]["arms"]["atp"]["state"])
    for j, z in enumerate(prefix):
        session = reader.capture(owner, CUT, z, f"pair-{j}", expected=memory.generation)
        output = session.advance(state, expected_pin=session.pin)
        require(
            tuple(i for i, _ in output.measured) == selected[j],
            "different paired route",
        )
        for i, forecast in enumerate(output.forecasts):
            status[f"{forecast.context}.{forecast.status}"] += 1
            if forecast.status == "inferred":
                require(
                    np.array_equal(forecast.frames, curves["paired"][j, i]),
                    "unmatched paired forecast",
                )
            else:
                require(not forecast.frames, "paired refusal leaked prediction")
        if all(f.status == "inferred" for f in output.forecasts):
            admitted.append(j)
    return {
        "exploratory": seed == PRIMARY[0],
        "reductions": reductions,
        "pass": len(reductions) == 2 and min(reductions.values()) >= 0.05,
        "scores": scores,
        "random": _distribution(draws, truth, scores["paired"]["roll"]),
        "status": dict(status),
        "both": len(admitted),
        "accepted": _scores(curves["paired"][admitted], truth[admitted])
        if admitted
        else None,
        "cal": {k: asdict(reader.calibration(8, k)) for k in (*MODES, "effect")},
        "additional_arrays": reader.allocation(),
    }


def _runtime(reader, memory, meta, prefix, truth, diagnostic, masks):
    """Replay the four measured chemistry arms at identical M, prefixes and paths."""
    states = {k: MetabolicState(**a["state"]) for k, a in meta["probe"]["arms"].items()}
    sources = [
        w["prompt_sha"]
        for w in meta["witnesses"]
        if w["partition"] == "test" and w["mode"] == MODES[0]
    ]
    generation = memory.generation
    statuses = {8: Counter(), 16: Counter()}
    accepted = {8: [], 16: []}
    pairs = {8: [], 16: []}
    for j, (z, source) in enumerate(zip(prefix, sources, strict=True)):

        def capture(z=z, source=source):
            return reader.capture(meta["owner"], CUT, z, source, expected=generation)

        s = capture()
        low = s.advance(states["atp"], expected_pin=s.pin)
        other = capture()
        ado = other.advance(states["ado"], expected_pin=other.pin)
        blank = s.advance(states["empty"], expected_pin=s.pin)
        fresh = capture()
        empty = fresh.advance(states["empty"], expected_pin=fresh.pin)
        require(
            ado == low
            and blank == empty
            and empty.status == "deferred"
            and not empty.measured
            and not empty.forecasts
            and not fresh._cursor.indices,
            "chemistry mismatch",
        )
        restored = s.advance(states["normal"], expected_pin=s.pin)
        high = fresh.advance(states["normal"], expected_pin=fresh.pin)
        require(
            restored == high
            and high.measured[:8] == low.measured
            and len(set(s._cursor.indices)) == len(s._cursor.indices) == 16,
            "resume changed the observation",
        )
        for b, out in ((8, low), (16, high)):
            require(tuple(i for i, _ in out.measured) == masks[b][j], "mask mismatch")
            require(len(out.forecasts) == 2, "missing channel")
            for i, f in enumerate(out.forecasts):
                require(
                    not f.execution_permitted
                    and f.factual_authority is None
                    and f.context == MODES[i],
                    "authority or mode mismatch",
                )
                statuses[b][f"{f.context}.{f.status}"] += 1
                if f.status == "inferred":
                    require(
                        np.array_equal(f.frames, diagnostic[b][j, i]),
                        "unmatched forecast",
                    )
                    accepted[b].append((j, i))
                else:
                    require(not f.frames, "refusal leaked prediction")
            if all(f.status == "inferred" for f in out.forecasts):
                pairs[b].append(j)
    require(generation == memory.generation, "read mutated memory")
    audit = {}
    for b, ids in accepted.items():
        index = tuple(zip(*ids, strict=True))
        audit[str(b)] = {
            "status": dict(statuses[b]),
            "accepted": len(ids),
            "total": 2 * len(prefix),
            "accepted_error": relative(diagnostic[b][index], truth[index])
            if ids
            else None,
            "both": len(pairs[b]),
            "pair_scores": _scores(diagnostic[b][pairs[b]], truth[pairs[b]])
            if pairs[b]
            else None,
            "cal": {
                k: {
                    **asdict(reader.calibration(b, k)),
                    "partial_pass": reader.calibration(b, k).passed,
                }
                for k in MODES
            },
        }
    return {
        "by_budget": audit,
        "matched_resume": len(prefix),
        "matched_atp_ado": len(prefix),
        "empty_deferred": len(prefix),
    }


def _lifecycle(reader, memory, meta, rows, prefix):
    """No mutation of native state. Revoke one fit group only in the first branch."""
    owner, generation = meta["owner"], memory.generation
    sessions = [
        reader.capture(owner, CUT, z, f"revision-{j}", expected=generation)
        for j, z in enumerate(prefix)
    ]
    state = MetabolicState(0.5, 0.0)
    initial = [s.advance(state, expected_pin=s.pin) for s in sessions]
    require(
        memory.revise(rows, expected=generation) == generation,
        "sham changed generation",
    )
    sibling = memory.channel(MODES[1])
    remove = tuple(
        r for r in rows if r.context == MODES[0] and r.group == rows[0].group
    )
    revised = memory.revise(
        revoke=tuple(r.receipt() for r in remove), expected=generation
    )
    require(memory.channel(MODES[1]) is sibling, "unrelated path changed")
    changed = memory.channel(MODES[0]).path
    require(
        all(s.advance(state, expected_pin=s.pin).status == "stale" for s in sessions),
        "paused reader survived revocation",
    )
    try:
        MeshAttention(memory, owner, CUT, expected=revised)
    except ValueError as exc:
        require("unpaired" in str(exc), "unexpected revision error")
    else:
        raise ValueError("unpaired reader accepted")
    restored = memory.revise(remove, expected=revised)
    require(
        memory.channel(MODES[1]) is sibling and restored != generation,
        "lost sibling or ABA",
    )
    fresh = MeshAttention(memory, owner, CUT, expected=restored)
    for j, (old, z) in enumerate(zip(initial, prefix, strict=True)):
        s = fresh.capture(owner, CUT, z, f"revision-{j}", expected=restored)
        new = s.advance(state, expected_pin=s.pin)
        require(
            new.pin != old.pin
            and old.measured == new.measured
            and [(f.status, f.frames) for f in old.forecasts]
            == [(f.status, f.frames) for f in new.forecasts],
            "restoration mismatch",
        )
    require(reader._paths == fresh._paths and not reader.current(), "path restoration")
    return {
        "withdraw_unchanged": True,
        "removed_sustain": len(remove),
        "stale": len(initial),
        "restored": len(initial),
        "unpaired_blocked": True,
        "sustain_full_shift": relative(
            changed.predict(prefix), fresh._paths[0].predict(prefix)
        ),
    }


def evaluate(data, meta):
    parts, overlaps = _split(data, meta)
    require(
        all(
            not row["repeated_prefixes"] and not row["seen_in_previous"]
            for row in overlaps.values()
        ),
        "cross-partition repeat",
    )
    owner, rows = meta["owner"], _rows(data, meta)
    memory = MeshMemory(owner, 256, CUT, 5, rms=True)
    pin = memory.revise(rows, expected=memory.generation)
    reader = MeshAttention(memory, owner, CUT, expected=pin)
    fit, _ = _paired(memory, owner, CUT, pin)
    prefix = parts["test"][:, 0, :2].copy()
    truth = parts["test"][:, :, 2:]
    scores, pred, masks, orders = _evaluate(fit, reader, prefix, truth, meta["seed"])
    runtime = _runtime(reader, memory, meta, prefix, truth, pred, masks)
    channels = {
        k: {
            "status": memory.channel(k).status,
            "cal": memory.channel(k).validation,
            "history": memory.channel(k).path.history,
        }
        for k in MODES
    }
    zero_spikes = sum(s == 0 for w in meta["witnesses"] for s in w["spikes"])
    return {
        "capture": {k: v for k, v in meta.items() if k != "witnesses"},
        "witnesses_sha": sha256(encode(meta["witnesses"])).hexdigest(),
        "zero_spikes": zero_spikes,
        "zero_mesh": int(np.all(data == 0, axis=-1).sum()),
        "splits": overlaps,
        "generation": pin,
        "prefix_sha": digest(prefix),
        "bytes": {**memory.allocation(), "additional_arrays": reader.allocation()},
        "channels": channels,
        "runtime": runtime,
        "scores": scores,
        "secondary": _secondary(
            memory, meta, fit, prefix, truth, pred[8], masks[8], orders
        ),
        "revision": _lifecycle(reader, memory, meta, rows, prefix),
    }


def run(folder, seeds):
    records = []
    for seed in seeds:
        data, meta = load(folder / f"mesh-{seed}.npz")
        require(meta["seed"] == seed, "wrong file")
        result = evaluate(data, meta)
        records.append(result)
        print(
            seed,
            result["scores"]["curve"]["8"],
            result["scores"]["primary"]["reduction"],
            flush=True,
        )
    require(len({r["capture"]["owner"] for r in records}) == len(seeds), "owner reuse")
    return {
        "version": VERSION,
        "primary_seeds": PRIMARY,
        "replication_seeds": REPEAT,
        "random_orders": RANDOM,
        "target_permutations": SHUFFLES,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, choices=PRIMARY + REPEAT)
    args = parser.parse_args()
    result = run(
        args.traces, (args.seed,) if args.seed is not None else PRIMARY + REPEAT
    )
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
