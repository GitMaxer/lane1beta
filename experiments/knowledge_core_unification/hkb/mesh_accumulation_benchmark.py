"""HKB-10: prospective cycles on real paired Mesh measurements, detached from Flat."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .contract import require
from .mesh_accumulation import AccumulatingMemory
from .mesh_accumulation_capture import SEEDS, load
from .mesh_attention import MetabolicState, _delta
from .mesh_benchmark import _rows, _scores
from .mesh_capture import CUT, MODES, TICKS, digest
from .mesh_error import ErrorAttention, _pilot
from .mesh_error_benchmark import _live
from .mesh_error_transfer import _project
from .mesh_memory import MeshMemory, Witness

CONTROLS = ("frozen", "mean", "nearest", "last_segment")


def _panels(data, meta, *, tune=0, transfer=8, verify=0):
    """The sole shared topics are support and its separate paraphrase panel."""
    split, sources, groups = {}, {}, {}
    seen_prefixes, seen_prompts = set(), set()
    counts = {"fit": 16, "cal": 8, "support": 8, "revisit": 8, "transfer": transfer}
    if tune:
        counts["tune"] = tune
    if verify:
        counts["verify"] = verify
    require(
        len(data) == len(meta["witnesses"]) == 2 * sum(counts.values()), "panel count"
    )
    for part, count in counts.items():
        indices = [i for i, w in enumerate(meta["witnesses"]) if w["partition"] == part]
        require(len(indices) == count * 2, "wrong panel size")
        names = [meta["witnesses"][i] for i in indices[::2]]
        panel = data[indices].reshape(count, 2, TICKS, 256)[:, :, CUT - 2 :]
        require(np.array_equal(panel[:, 0, :2], panel[:, 1, :2]), "divergent pair")
        groups[part] = tuple(w["topic"] for w in names)
        sources[part] = tuple(w["prompt_sha"] for w in names)
        for z, src in zip(panel[:, 0, :2], sources[part], strict=True):
            token = digest(np.where(z == 0.0, 0.0, z))
            require(
                token not in seen_prefixes and src not in seen_prompts, "panel overlap"
            )
            seen_prefixes.add(token)
            seen_prompts.add(src)
        split[part] = panel
    independent = set()
    for part in counts:
        if part == "revisit":
            continue
        topics = groups[part]
        require(
            topics[::2] == topics[1::2] and len(set(topics)) * 2 == len(topics),
            "two forms per topic",
        )
        require(independent.isdisjoint(topics), "topic overlap")
        independent.update(topics)
    require(groups["support"] == groups["revisit"], "unmatched paraphrases")
    return split, sources, groups


def _pair(panel, owner, source, topic):
    return tuple(
        Witness.measured(owner, mode, source, topic, "support", CUT, v)
        for mode, v in zip(MODES, panel, strict=True)
    )


def _predict(state, keys, base, last):
    """Common opened inputs and frozen base for every comparison, no targets."""
    distance = np.linalg.norm(keys[:, None] - state.keys[None], axis=2)
    selected = [s.source in last for s in state.sources]
    alpha = _project(state.keys[selected], keys)[:, None, None]
    a, b = state.errors[selected]
    predictions = {"frozen": base, "accumulated": state.apply(keys, base)}
    for label, correction in (
        ("nearest", state.errors[distance.argmin(axis=1)]),
        ("mean", state.errors.mean(axis=0)),
        ("last_segment", a + alpha * (b - a)),
        (
            "shifted",
            np.tensordot(state.weights(keys), np.roll(state.errors, 1, axis=0), axes=1),
        ),
    ):
        candidate = base.copy()
        candidate[:, 0] += correction
        predictions[label] = candidate
    require(
        all(np.array_equal(p[:, 1], base[:, 1]) for p in predictions.values()),
        "withdrawal drift",
    )
    return predictions


def _trajectory(reader, inputs, pairs, order):
    """Neither revisit nor transfer targets are available to the update loop."""
    memory = AccumulatingMemory(reader)
    history, seen = [], []
    for group in order:
        indices = [2 * group, 2 * group + 1]
        rows = pairs[indices[0]] + pairs[indices[1]]
        memory.revise(rows, expected=memory.generation)
        seen.extend(indices)
        packet = memory.checkpoint()
        memory = AccumulatingMemory.restore(reader, packet, expected=memory.generation)
        require(memory.checkpoint() == packet, "checkpoint round-trip")
        state = memory._state
        history.append(
            {
                "allocation": memory.allocation(),
                "anchors": state.apply(*inputs["support"])[seen],
                "revisit": state.apply(*inputs["revisit"]),
                "transfer": _predict(
                    state, *inputs["transfer"], {w.source for w in rows}
                ),
            }
        )
    return memory, history


def _transitions(before, after, actual):
    d = _delta(actual)
    old = np.sum(_delta(before) * d, axis=(1, 2)) > 1e-10
    new = np.sum(_delta(after) * d, axis=(1, 2)) > 1e-10
    return {"gained": int((~old & new).sum()), "lost": int((old & ~new).sum())}


def _summarize(history, split, order, frozen_revisit):
    stages, seen = [], []
    immediate = np.empty_like(split["revisit"][:, :, 2:])
    prior = np.empty_like(immediate)
    last = frozen_revisit
    for stage, group in zip(history, order, strict=True):
        indices = [2 * group, 2 * group + 1]
        seen.extend(indices)
        prior[indices] = last[indices]
        last = stage["revisit"]
        immediate[indices] = last[indices]
        actual = split["support"][seen, :, 2:]
        mismatch = np.linalg.norm(
            (_delta(stage["anchors"]) - _delta(actual)).reshape(len(seen), -1), axis=1
        )
        require(float(mismatch.max()) < 1e-8, "forgotten support")
        stages.append(
            {
                "allocation": stage["allocation"],
                "max_anchor_error": float(mismatch.max()),
                "seen_paraphrases": _scores(
                    stage["revisit"][seen], split["revisit"][seen, :, 2:]
                ),
                "transfer": {
                    k: _scores(v, split["transfer"][:, :, 2:])
                    for k, v in stage["transfer"].items()
                },
            }
        )
    # The last topic has had no subsequent updates. Exclude it from retention.
    previous = seen[:-2]
    targets = split["revisit"][previous, :, 2:]
    final = history[-1]["revisit"][previous]
    return {
        "stages": stages,
        "acquisition": {
            "count": len(seen),
            "before": _scores(prior, split["revisit"][:, :, 2:]),
            "after": _scores(immediate, split["revisit"][:, :, 2:]),
            **_transitions(prior, immediate, split["revisit"][:, :, 2:]),
        },
        "retention": {
            "count": len(previous),
            "frozen": _scores(frozen_revisit[previous], targets),
            "immediate": _scores(immediate[previous], targets),
            "final": _scores(final, targets),
            **_transitions(immediate[previous], final, targets),
        },
    }


def _live_audit(memory, owner, panel, sources, outputs, predicted, probe):
    """Match the diagnostic API to the offline result on originally admitted pairs."""
    states = {k: MetabolicState(**v["state"]) for k, v in probe["arms"].items()}
    kept, sessions = [], []
    for i, (z, source, expected) in enumerate(
        zip(panel, sources, outputs, strict=True)
    ):
        s = memory.capture(owner, CUT, z, source, expected=memory.generation)
        paused = s.advance(states["empty"], expected_pin=s.pin)
        require(
            paused.status == "deferred"
            and paused.proposal is None
            and not paused.base.measured,
            "energy leak",
        )
        low = s.advance(states["atp"], expected_pin=s.pin)
        require(len(low.base.measured) == 8, "wrong ATP pilot")
        if len(expected.measured) > 8:
            require(low.status == "pending" and low.proposal is None, "early proposal")
        ready = s.advance(states["normal"], expected_pin=s.pin)
        require(ready.base == expected, "changed frozen decision or original forecast")
        if all(f.status == "inferred" for f in expected.forecasts):
            f = ready.proposal
            require(
                ready.status == "diagnostic"
                and f.status == "unqualified"
                and f.factual_authority is None
                and not f.execution_permitted
                and np.allclose(f.frames, predicted[i, 0], rtol=0, atol=1e-12),
                "unmatched shadow proposal",
            )
            kept.append(i)
        else:
            require(
                ready.status == "base_refusal" and ready.proposal is None,
                "expanded admission",
            )
        sessions.append(s)
    return kept, sessions


def _revision_audit(memory, pairs, inputs, sessions):
    """Test misreported continuation and rollback only after closing the trial."""

    def read():
        return memory._state.apply(*inputs)

    before, initial = read(), memory.generation
    a, b = next(
        ((a, b) for a, b in pairs if not np.array_equal(a.array()[2:], b.array()[2:])),
        pairs[0],
    )
    require(memory.revise((a, b), expected=initial) == initial, "sham changed memory")
    # Fault injection on a disposable journal. Not an additional physical witness.
    z = a.array().copy()
    z[2:] = 2 * b.array()[2:] - z[2:]
    if np.array_equal(z, a.array()):
        z[2, 0] += 1.0
    corrupted = replace(a, values=z.tobytes())
    try:
        memory.revise((corrupted, b), expected=initial)
    except ValueError as exc:
        require("conflict" in str(exc), "unexpected fault")
    else:
        raise AssertionError("silent overwrite")
    require(
        memory.generation == initial and np.array_equal(before, read()),
        "non-atomic conflict",
    )
    bad = memory.revise(
        (corrupted, b), expected=initial, revoke=(memory.receipts()[a.source],)
    )
    fault = read()
    require(np.array_equal(before[:, 1], fault[:, 1]), "unprotected withdrawal")
    high = MetabolicState(1.0, 0.0)
    require(
        all(s.advance(high, expected_pin=s.pin).status == "stale" for s in sessions),
        "old observation survived revision",
    )
    fixed = memory.revise((a, b), expected=bad, revoke=(memory.receipts()[a.source],))
    require(np.array_equal(read(), before), "correction drift")
    receipts = memory.receipts()
    reduced = memory.revise(
        revoke=tuple(
            receipts[w.source] for w in pairs[-2] + pairs[-1] if w.context == MODES[0]
        ),
        expected=fixed,
    )
    removed = read()
    final = memory.revise(pairs[-2] + pairs[-1], expected=reduced)
    require(
        len({initial, bad, fixed, reduced, final}) == 5
        and np.array_equal(read(), before),
        "revision reuse or inexact recovery",
    )
    return {
        "sham_unchanged": True,
        "conflict_blocked": True,
        "stale_sessions": len(sessions),
        "fault_changed": int(np.any(before != fault, axis=(1, 2, 3)).sum()),
        "revoke_changed": int(np.any(before != removed, axis=(1, 2, 3)).sum()),
        "correction_exact": True,
        "restoration_exact": True,
    }


def _influence(reader, memory, pairs, inputs):
    """Post-trial intervention on every binding. Never consumes transfer targets."""
    packet = memory.checkpoint()
    copy = AccumulatingMemory.restore(reader, packet, expected=memory.generation)
    anchors = copy._state.apply(*inputs["support"])
    baseline = copy._state.apply(*inputs["transfer"])
    weights = copy._state.weights(inputs["transfer"][0])
    columns = {s.source: j for j, s in enumerate(copy._state.sources)}
    changed = np.zeros_like(weights, dtype=bool)
    peak_error, peak_drift, nonzero = 0.0, 0.0, 0
    for i, (a, b) in enumerate(pairs):
        target = a.array()[2:] - b.array()[2:]
        if np.linalg.norm(target) <= 1e-10:
            continue
        nonzero += 1
        z = a.array().copy()
        z[2:] = b.array()[2:] - target
        inverted = replace(a, values=z.tobytes())
        source = a.source
        damaged = copy.revise(
            (inverted, b), expected=copy.generation, revoke=(copy.receipts()[source],)
        )
        observed = copy._state.apply(*inputs["support"])
        require(np.linalg.norm(_delta(observed)[i] + target) < 1e-8, "missed fault")
        protected = np.arange(len(anchors)) != i
        drift = np.linalg.norm(observed[protected] - anchors[protected])
        peak_drift = max(peak_drift, float(drift))
        require(drift < 1e-8, "damage to another anchor")
        altered = copy._state.apply(*inputs["transfer"])
        require(np.array_equal(altered[:, 1], baseline[:, 1]), "changed withdrawal")
        col = columns[source]
        actual = altered[:, 0] - baseline[:, 0]
        expected = -2 * weights[:, col, None, None] * target
        error = np.linalg.norm(actual - expected)
        peak_error = max(peak_error, float(error))
        require(error < 1e-8, "unexplained transfer shift")
        changed[:, col] = np.linalg.norm(actual, axis=(1, 2)) > 1e-10
        copy.revise((a, b), expected=damaged, revoke=(copy.receipts()[source],))
        require(
            np.array_equal(copy._state.apply(*inputs["support"]), anchors)
            and np.array_equal(copy._state.apply(*inputs["transfer"]), baseline),
            "inexact recovery",
        )
    require(memory.checkpoint() == packet, "fault escaped audit copy")
    return {
        "inverted_and_restored": nonzero,
        "silent_skipped": len(pairs) - nonzero,
        "protected_checks": nonzero * (len(pairs) - 1),
        "protected_max_drift": peak_drift,
        "transfer_max_discrepancy": peak_error,
        "influential_sources": int(changed.any(axis=0).sum()),
        "affected_queries": int(changed.any(axis=1).sum()),
        "changed_pairs": int(changed.sum()),
        "tested_pairs": len(weights) * nonzero,
        "mean_effective_sources": float(np.mean(1 / np.sum(weights**2, axis=1))),
    }


def _verdict(scores):
    """Freeze the preregistered primary criterion, with no silent-denominator pass."""
    base, result = scores["frozen"], scores["accumulated"]
    best = min(CONTROLS, key=lambda k: scores[k]["effect_error"] or 0.0)
    denominator = scores[best]["effect_error"]
    gain = None if not denominator else 1 - result["effect_error"] / denominator
    return {
        "strongest_control": best,
        "gain": gain,
        "pass": bool(
            gain is not None
            and gain >= 0.05
            and base["roll"] is not None
            and result["roll"] <= base["roll"]
            and result["correct"] >= base["correct"]
        ),
    }


def _alignment(frozen, proposed, target):
    """Post-trial error decomposition. Never feed these terms into the reader."""
    actual = _delta(target)
    residual = actual - _delta(frozen)
    step = _delta(proposed) - _delta(frozen)
    dot = np.sum(residual * step, axis=(1, 2))
    cost = np.sum(step * step, axis=(1, 2))
    energy = float(np.sum(actual * actual))
    return {
        "count": len(cost),
        "zero_step": int(np.count_nonzero(cost == 0)),
        "nonpositive": int(np.count_nonzero((cost > 0) & (dot <= 0))),
        "overshoot_or_tie": int(np.count_nonzero((dot > 0) & (2 * dot <= cost))),
        "improved": int(np.count_nonzero(2 * dot > cost)),
        "squared_cost": float(cost.sum() / energy) if energy > 1e-24 else None,
        "twice_alignment": float(2 * dot.sum() / energy) if energy > 1e-24 else None,
    }


def _trial(data, meta):
    split, sources, groups = _panels(data, meta)
    owner = meta["owner"]
    base = MeshMemory(owner, 256, CUT, 5, rms=True)
    gen = base.revise(_rows(data, meta), expected=base.generation)
    reader = ErrorAttention(base, owner, CUT, expected=gen)
    frozen_pin = reader._evidence
    inputs, readings = {}, {}
    for part in ("support", "revisit", "transfer"):
        outputs, _ = _live(
            reader,
            owner,
            gen,
            split[part][:, 0, :2].copy(),
            sources[part],
            meta["probe"],
        )
        readings[part] = outputs
        inputs[part] = _pilot(reader, outputs)
    pairs = [
        _pair(z, owner, source, topic)
        for z, source, topic in zip(
            split["support"], sources["support"], groups["support"], strict=True
        )
    ]
    order = tuple(range(4))
    memory, forward = _trajectory(reader, inputs, pairs, order)
    _, reverse = _trajectory(reader, inputs, pairs, order[::-1])
    final = forward[-1]["transfer"]["accumulated"]
    require(
        np.array_equal(final, reverse[-1]["transfer"]["accumulated"])
        and np.array_equal(forward[-1]["revisit"], reverse[-1]["revisit"]),
        "insertion-order drift",
    )
    kept, sessions = _live_audit(
        memory,
        owner,
        split["transfer"][:, 0, :2].copy(),
        sources["transfer"],
        readings["transfer"],
        final,
        meta["probe"],
    )
    # First use of held future frames as targets. No update consumes them.
    primary = _summarize(forward, split, order, inputs["revisit"][1])
    other = _summarize(reverse, split, order[::-1], inputs["revisit"][1])
    verdict = _verdict(primary["stages"][-1]["transfer"])
    target = split["transfer"][:, :, 2:]
    influence = _influence(reader, memory, pairs, inputs)
    revision = _revision_audit(memory, pairs, inputs["transfer"], sessions)
    require(
        base.generation == gen and reader.current() and reader._evidence == frozen_pin,
        "changed reader",
    )
    report = {
        "seed": meta["seed"],
        "ticks": meta["ticks"],
        "mesh_sha": meta["mesh_sha"],
        "rollback_exact": meta["rollback_exact"],
        "torch": meta["torch"],
        "numpy": meta["numpy"],
        "silent_ticks": sum(s == 0 for w in meta["witnesses"] for s in w["spikes"]),
        "silent_mesh": int(np.all(data == 0, axis=-1).sum()),
        "transfer_count": len(final),
        "original_admissions": len(kept),
        "base_refusals": len(final) - len(kept),
        "status_counts": {
            k: dict(
                Counter(f.context + "." + f.status for o in rows for f in o.forecasts)
            )
            for k, rows in readings.items()
        },
        "diagnostic_subset": _scores(final[kept], target[kept]) if kept else None,
        "mean_blocks": float(np.mean([len(o.measured) for o in readings["transfer"]])),
        "transfer_direction": _transitions(inputs["transfer"][1], final, target),
        "frozen_revisit": _scores(inputs["revisit"][1], split["revisit"][:, :, 2:]),
        "final_revisit": _scores(forward[-1]["revisit"], split["revisit"][:, :, 2:]),
        "same_final_reverse": True,
        "exact_restarts": len(forward) + len(reverse),
        "forward": primary,
        "reverse": other,
        "revision": revision,
        "influence": influence,
        **verdict,
    }
    diagnostics = {
        "seed": meta["seed"],
        "transfer": _alignment(inputs["transfer"][1], final, target),
        "revisit": _alignment(
            inputs["revisit"][1], forward[-1]["revisit"], split["revisit"][:, :, 2:]
        ),
    }
    return report, diagnostics


def evaluate(data, meta):
    """Keep the original public report independent of post-trial analyses."""
    return _trial(data, meta)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--alignment", type=Path, help="separate post-trial diagnostics"
    )
    args = parser.parse_args()
    if args.alignment and args.alignment.resolve() == args.out.resolve():
        parser.error("use separate report and alignment files")
    reports, diagnostics, owners = [], [], set()
    for seed in SEEDS:
        data, meta = load(args.traces / f"mesh-{seed}.npz")
        require(meta["seed"] == seed and meta["owner"] not in owners, "owner mismatch")
        owners.add(meta["owner"])
        report, diagnostic = _trial(data, meta)
        reports.append(report)
        diagnostics.append(diagnostic)
        print(seed, reports[-1]["gain"], reports[-1]["pass"], flush=True)
    result = {"records": reports, "pass": all(r["pass"] for r in reports)}
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.alignment:
        args.alignment.write_text(
            json.dumps(diagnostics, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
