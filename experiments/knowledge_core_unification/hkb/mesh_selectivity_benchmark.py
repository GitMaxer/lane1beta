"""HKB-11. Fixed-dose controls and topic-held-out Mesh transfer before admission."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

from .contract import require
from .mesh_accumulation import AccumulatingMemory
from .mesh_accumulation_benchmark import _panels, _transitions
from .mesh_attention import MODES, MetabolicState, _delta
from .mesh_benchmark import _rows, _scores
from .mesh_capture import CUT
from .mesh_error import ErrorAttention, _pilot
from .mesh_error_benchmark import _live
from .mesh_memory import MeshMemory, Witness
from .mesh_selectivity import SelectiveReader, _features
from .mesh_selectivity_capture import SEEDS, load

CONTROLS = ("frozen", "full", "constant")


def _observations(part, panel, sources, groups, owner):
    return tuple(
        Witness.measured(owner, mode, source, topic, part, CUT, frames)
        for pair, source, topic in zip(panel, sources, groups, strict=True)
        for frames, mode in zip(pair, MODES, strict=True)
    )


def _predict(selector, keys, base):
    """Make each decision separately, exactly as with an isolated query."""
    state = selector._memory._state
    features, steps = zip(
        *(_features(state, k[None], b[None]) for k, b in zip(keys, base, strict=True)),
        strict=True,
    )
    x, step = np.vstack(features), np.vstack(steps)
    active = np.any(step != 0, axis=(1, 2))
    rule = selector._rule
    chosen = np.asarray([rule.gains(row[None])[0] for row in x]) * active
    gains = {
        "frozen": np.zeros(len(x)),
        "full": active.astype(float),
        "constant": rule.constant * active,
        "without_stability": selector._ablated.gains(x[:, 1:]) * active,
        "selective": chosen,
        # Diagnostic only. Uses the marginal dose, not response labels.
        "mean_dose": np.full(len(x), chosen.mean()),
    }
    predictions = {}
    for mode, gain in gains.items():
        prediction = base.copy()
        prediction[:, 0] += gain[:, None, None] * step
        predictions[mode] = prediction
    require(
        np.allclose(state.apply(keys, base), predictions["full"], rtol=0, atol=1e-10),
        "HKB-10 mismatch",
    )
    return predictions, gains, x[:, 0], step


def _cycles(reader, anchors, tuning, opened):
    """There are no held responses in this interface."""
    memory = AccumulatingMemory(reader)
    history = []
    for i in range(4):
        memory.revise(anchors[4 * i : 4 * (i + 1)], expected=memory.generation)
        packet = memory.checkpoint()
        memory = AccumulatingMemory.restore(reader, packet, expected=memory.generation)
        require(memory.checkpoint() == packet, "checkpoint drift")
        selector = SelectiveReader(memory, tuning, expected=memory.generation)
        history.append(
            {
                "rule": selector._rule,
                "pin": selector.generation,
                "transfer": _predict(selector, *opened["transfer"]),
                "revisit": _predict(selector, *opened["revisit"]),
            }
        )
    return selector, history


def _audit(selector, owner, prefixes, sources, readings, probe, panel):
    states = {k: MetabolicState(**a["state"]) for k, a in probe["arms"].items()}
    predictions, gains = panel[:2]
    statuses, sessions = [], []
    for i, (z, source, reference) in enumerate(
        zip(prefixes, sources, readings, strict=True)
    ):
        s = selector.capture(owner, CUT, z, source, expected=selector.generation)
        empty = s.advance(states["empty"], expected_pin=s.pin)
        require(
            empty.status == "deferred"
            and not empty.base.measured
            and empty.proposal is None,
            "energy debt",
        )
        low = s.advance(states["atp"], expected_pin=s.pin)
        if len(reference.measured) > 8:
            require(low.status == "pending" and low.proposal is None, "premature read")
        ready = s.advance(states["normal"], expected_pin=s.pin)
        require(ready.base == reference, "changed frozen reader")
        if not all(f.status == "inferred" for f in reference.forecasts):
            require(
                ready.status == "base_refusal"
                and ready.proposal is None
                and ready.gain is None,
                "bypassed refusal",
            )
        elif gains["selective"][i] == 0:
            require(
                ready.status == "abstained"
                and ready.proposal is None
                and ready.gain == 0,
                "missing abstention",
            )
        else:
            f = ready.proposal
            require(
                ready.status == "diagnostic"
                and f.status == "unqualified"
                and f.factual_authority is None
                and not f.execution_permitted
                and abs(ready.gain - gains["selective"][i]) < 1e-10
                and np.allclose(
                    f.frames, predictions["selective"][i, 0], rtol=0, atol=1e-10
                ),
                "unsafe or different proposal",
            )
        statuses.append(ready.status)
        sessions.append(s)
    return {
        "count": len(sessions),
        "base_admitted": len(sessions) - statuses.count("base_refusal"),
        "proposals": statuses.count("diagnostic"),
        "statuses": dict(Counter(statuses)),
        "base_statuses": dict(
            Counter(f.context + "." + f.status for r in readings for f in r.forecasts)
        ),
        "mean_blocks": float(np.mean([len(r.measured) for r in readings])),
    }, sessions


def _revision(selector, sessions, anchors, tuning, opened, original):
    """After closing the trial, remove a topic, check old pins and restore it."""
    m = selector._memory
    revoked = [m.receipts()[w.source] for w in anchors[-4::2]]
    reduced = m.revise(revoke=tuple(revoked), expected=m.generation)
    require(
        not selector.current()
        and all(
            s.advance(MetabolicState(1.0, 0.0), expected_pin=s.pin).status == "stale"
            for s in sessions
        ),
        "stale session leak",
    )
    restored = m.revise(anchors[-4:], expected=reduced)
    fresh = SelectiveReader(m, tuning, expected=restored)
    require(
        fresh.generation != selector.generation
        and fresh._rule == selector._rule
        and fresh._ablated == selector._ablated,
        "revision pin or model drift",
    )
    for name in opened:
        pred, dose, _, _ = _predict(fresh, *opened[name])
        for method in dose:
            require(
                np.array_equal(pred[method], original[name][0][method])
                and np.array_equal(dose[method], original[name][1][method]),
                "restoration drift",
            )
    return {"stale_sessions": len(sessions), "restored_exact": True}


def _outcomes(pred, target, base, gain):
    require(np.array_equal(pred[:, 1], base[:, 1]), "withdrawal drift")
    change = np.sum((_delta(pred) - _delta(target)) ** 2, axis=(1, 2))
    change -= np.sum((_delta(base) - _delta(target)) ** 2, axis=(1, 2))
    return {
        **_scores(pred, target),
        "count": len(target),
        "applied": int(np.count_nonzero(gain)),
        "mean_gain": float(gain.mean()),
        "helped": int((change < 0).sum()),
        "harmed": int((change > 0).sum()),
        "unchanged": int((change == 0).sum()),
        **_transitions(base, pred, target),
    }


def _permutation(base, target, step, gain):
    """Exactly enumerate the fixed set of paired doses, keeping each role in place."""
    n = len(gain) // 2
    require(1 <= n <= 6 and len(gain) == 2 * n, "permutation panel size")
    residual = _delta(target) - _delta(base)
    cost = np.sum(step * step, axis=(1, 2))
    benefit = 2 * np.sum(residual * step, axis=(1, 2))
    schedules = gain.reshape(n, 2)[list(permutations(range(n)))].reshape(-1, n * 2)
    losses = np.sum(schedules**2 * cost - schedules * benefit, axis=1)
    tolerance = 1e-12 * max(float(np.max(abs(losses))), 1e-24)
    return {
        "assignments": len(losses),
        "no_worse": int((losses <= losses[0] + tolerance).sum()),
        "distinct": len(np.unique(schedules, axis=0)),
        "mean_gain_by_role": gain.reshape(n, 2).mean(axis=0).tolist(),
    }


def _score(panel, target):
    predictions, gains, stability, step = panel
    base = predictions["frozen"]
    return {
        "methods": {
            k: _outcomes(p, target, base, gains[k]) for k, p in predictions.items()
        },
        "stability_range": [float(stability.min()), float(stability.max())],
        "permutation": _permutation(base, target, step, gains["selective"]),
    }


def _verdict(methods):
    base, result = methods["frozen"], methods["selective"]
    best = min(CONTROLS, key=lambda k: methods[k]["effect_error"] or 0.0)
    error = methods[best]["effect_error"]
    gain = None if not error else 1 - result["effect_error"] / error
    checks = {
        "gain": gain is not None and gain >= 0.05,
        "coverage": result["count"] == 12 and 2 <= result["applied"] <= 10,
        "roll": base["roll"] is not None and result["roll"] <= base["roll"],
        "direction": result["correct"] >= base["correct"],
        "harm": result["harmed"] <= methods["full"]["harmed"],
    }
    return {
        "best_control": best,
        "relative_gain": gain,
        "checks": checks,
        "pass": all(checks.values()),
    }


def _retention(history, target):
    # The fourth topic has no subsequent updates.
    old = target[:-2]
    result = {}
    for method in ("selective", "full", "constant"):
        now = np.concatenate(
            [
                stage["revisit"][0][method][2 * i : 2 * i + 2]
                for i, stage in enumerate(history[:-1])
            ]
        )
        last = history[-1]["revisit"][0][method][:-2]
        result[method] = {
            "immediate": _scores(now, old),
            "final": _scores(last, old),
            **_transitions(now, last, old),
        }
    return {
        "count": len(old),
        "frozen": _scores(history[-1]["revisit"][0]["frozen"][:-2], old),
        **result,
    }


def evaluate(data, meta):
    split, sources, groups = _panels(data, meta, tune=12, transfer=12)
    owner = meta["owner"]
    base = MeshMemory(owner, 256, CUT, 5, rms=True)
    gen = base.revise(_rows(data, meta), expected=base.generation)
    reader = ErrorAttention(base, owner, CUT, expected=gen)
    frozen_pin = reader._evidence
    anchors, tuning = (
        _observations(p, split[p], sources[p], groups[p], owner)
        for p in ("support", "tune")
    )
    opened, readings = {}, {}
    for part in ("transfer", "revisit"):
        outputs, _ = _live(
            reader,
            owner,
            gen,
            split[part][:, 0, :2].copy(),
            sources[part],
            meta["probe"],
        )
        readings[part] = outputs
        opened[part] = _pilot(reader, outputs)
    selector, history = _cycles(reader, anchors, tuning, opened)
    final = history[-1]
    admissions, sessions = {}, []
    for part in opened:
        admissions[part], active = _audit(
            selector,
            owner,
            split[part][:, 0, :2].copy(),
            sources[part],
            readings[part],
            meta["probe"],
            final[part],
        )
        sessions.extend(active)
    # First use of held targets. They cannot change any predictor or abstention.
    target = split["transfer"][:, :, 2:]
    revisit = split["revisit"][:, :, 2:]
    stages = []
    for i, h in enumerate(history):
        predictions, doses = h["transfer"][:2]
        stages.append(
            {
                "pairs": 2 * (i + 1),
                "cutoff": h["rule"].cutoff,
                "constant": h["rule"].constant,
                "transfer": _outcomes(
                    predictions["selective"],
                    target,
                    predictions["frozen"],
                    doses["selective"],
                ),
            }
        )
    transfer = _score(final["transfer"], target)
    verdict = _verdict(transfer["methods"])
    revision = _revision(selector, sessions, anchors, tuning, opened, final)
    require(
        base.generation == gen and reader.current() and reader._evidence == frozen_pin,
        "changed reader",
    )
    return {
        "seed": meta["seed"],
        "mesh_sha": meta["mesh_sha"],
        "ticks": meta["ticks"],
        "rollback_exact": meta["rollback_exact"],
        "torch": meta["torch"],
        "numpy": meta["numpy"],
        "silent_ticks": sum(s == 0 for w in meta["witnesses"] for s in w["spikes"]),
        "silent_mesh": int(np.all(data == 0, axis=-1).sum()),
        "admissions": admissions,
        "stages": stages,
        "exact_restarts": len(history),
        "revision": revision,
        "retention": _retention(history, revisit),
        "transfer": transfer,
        "revisit": _score(final["revisit"], revisit),
        **verdict,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    reports, owners = [], set()
    for seed in SEEDS:
        data, meta = load(args.traces / f"mesh-{seed}.npz")
        require(meta["seed"] == seed and meta["owner"] not in owners, "owner mismatch")
        owners.add(meta["owner"])
        report = evaluate(data, meta)
        reports.append(report)
        print(seed, report["relative_gain"], report["pass"], flush=True)
    result = {"records": reports, "pass": all(r["pass"] for r in reports)}
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
