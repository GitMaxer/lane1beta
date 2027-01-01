"""HKB-12. Four writes and blinded transfer, with direction-matched controls."""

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
from .mesh_attention import MetabolicState, _delta
from .mesh_benchmark import _rows, _scores
from .mesh_capture import CUT, digest
from .mesh_error import ErrorAttention, _pilot
from .mesh_error_benchmark import _live
from .mesh_memory import MeshMemory
from .mesh_routing import PENALTY, RoutedReader, _geometry, _project
from .mesh_selectivity import SelectiveReader, _tuning_panel
from .mesh_selectivity_audit import _geometry as capacity
from .mesh_selectivity_benchmark import _observations, _outcomes, _predict

CONTROLS = ("frozen", "full", "constant", "selective")


def _routes(router, keys, base):
    routes, scores = zip(
        *(router._route(k[None], b[None]) for k, b in zip(keys, base, strict=True)),
        strict=True,
    )
    return np.stack(routes), np.stack(scores)


def _controls(router, selector, fixed, keys, base):
    """Same learned scores and penalty, restricting the solution to the HKB-10 ray."""
    state = router._memory._state
    predictions, dose, _, _ = _predict(selector, keys, base)
    pred = {name: predictions[name] for name in CONTROLS}
    mass = {name: dose[name] for name in CONTROLS}
    gram, _ = _geometry(state.errors)
    weights, scores = _routes(router, keys, base)
    full = state.weights(keys)
    energy = np.sum(full * (full @ gram + PENALTY * full), axis=1)
    gain = np.clip(np.sum(full * scores, axis=1) / energy, 0.0, 1.0)
    for name, w in (
        ("fixed_mix", np.broadcast_to(fixed, weights.shape)),
        ("same_head", full * gain[:, None]),
        ("same_mass", full * weights.sum(axis=1, keepdims=True)),
        ("routed", weights),
    ):
        require((w >= 0).all() and (w.sum(axis=1) <= 1 + 1e-12).all(), "unsafe mass")
        step = np.tensordot(w, state.errors, axes=1)
        pred[name] = base.copy()
        pred[name][:, 0] += step
        mass[name] = w.sum(axis=1) * np.any(step != 0, axis=(1, 2))
    return pred, mass, weights


def _cycles(reader, anchors, tuning, opened):
    """Tuning and support include responses. Held inputs contain keys and base only."""
    memory = AccumulatingMemory(reader)
    history = []
    for i in range(0, len(anchors), 4):
        memory.revise(anchors[i : i + 4], expected=memory.generation)
        packet = memory.checkpoint()
        memory = AccumulatingMemory.restore(reader, packet, expected=memory.generation)
        require(memory.checkpoint() == packet, "checkpoint drift")
        router = RoutedReader(memory, tuning, expected=memory.generation)
        selector = SelectiveReader(memory, tuning, expected=memory.generation)
        gram, axes = _geometry(memory._state.errors)
        residual = _tuning_panel(memory, tuning)[2]
        fixed = _project(
            gram, residual.reshape(len(residual), -1).dot(axes.T).mean(axis=0)
        )
        model = router._model
        stage = {
            "pin": router.generation,
            "pairs": len(memory._state.sources),
            "view": model.view,
            "ridge": model.ridge,
            "model_bytes": model.slope.nbytes
            + model.offset.nbytes
            + model.center.nbytes,
            "checkpoint_bytes": len(packet),
        }
        for part, (keys, base) in opened.items():
            stage[part] = _controls(router, selector, fixed, keys, base)
        history.append(stage)
    return router, history


def _audit(router, owner, prefixes, sources, outputs, probe, panel):
    states = {k: MetabolicState(**a["state"]) for k, a in probe["arms"].items()}
    pred, mass, weights = panel
    sessions, statuses = [], []
    for i, (prefix, source, ref) in enumerate(
        zip(prefixes, sources, outputs, strict=True)
    ):
        session = router.capture(owner, CUT, prefix, source, expected=router.generation)
        sessions.append(session)
        empty = session.advance(states["empty"], expected_pin=session.pin)
        require(
            empty.status == "deferred"
            and not empty.base.measured
            and empty.weights is empty.proposal is None,
            "energy debt",
        )
        low = session.advance(states["atp"], expected_pin=session.pin)
        ado = session.advance(states["ado"], expected_pin=session.pin)
        require(low == ado, "ATP/Ado mismatch")
        if len(ref.measured) > 8:
            require(
                low.status == "pending" and low.weights is low.proposal is None,
                "premature proposal",
            )
        ready = session.advance(states["normal"], expected_pin=session.pin)
        require(ready.base == ref, "sensor drift")
        statuses.append(ready.status)
        if not all(f.status == "inferred" for f in ref.forecasts):
            require(
                ready.status == "base_refusal"
                and ready.weights is ready.proposal is None,
                "bypassed refusal",
            )
            continue
        require(np.array_equal(ready.weights, weights[i]), "weight drift")
        if not mass["routed"][i]:
            require(
                ready.status == "abstained" and ready.proposal is None, "abstention"
            )
            continue
        f = ready.proposal
        require(
            ready.status == "diagnostic"
            and f.status == "unqualified"
            and f.factual_authority is None
            and not f.execution_permitted
            and np.allclose(f.frames, pred["routed"][i, 0], rtol=0, atol=1e-10),
            "unsafe or different proposal",
        )
    return {
        "count": len(sessions),
        "base_admitted": len(sessions) - statuses.count("base_refusal"),
        "proposals": statuses.count("diagnostic"),
        "statuses": dict(Counter(statuses)),
        "base_statuses": dict(
            Counter(f.context + "." + f.status for r in outputs for f in r.forecasts)
        ),
        "mean_blocks": float(np.mean([len(r.measured) for r in outputs])),
    }, sessions


def _revision(router, sessions, anchors, tuning, opened, original):
    m = router._memory
    tickets = m.receipts()
    revoked = tuple(tickets[w.source] for w in anchors[-4::2])
    reduced = m.revise(revoke=revoked, expected=m.generation)
    require(
        not router.current()
        and all(
            s.advance(MetabolicState(1.0, 0.0), expected_pin=s.pin).status == "stale"
            for s in sessions
        ),
        "stale session leak",
    )
    restored = m.revise(anchors[-4:], expected=reduced)
    fresh = RoutedReader(m, tuning, expected=restored)
    require(fresh.generation != router.generation, "reused generation")
    for part in opened:
        w, _ = _routes(fresh, *opened[part])
        pred = opened[part][1].copy()
        pred[:, 0] += np.tensordot(w, m._state.errors, axes=1)
        require(
            np.array_equal(w, original[part][2])
            and np.array_equal(pred, original[part][0]["routed"]),
            "restoration drift",
        )
    return {"stale_sessions": len(sessions), "restored_exact": True}


def _permutation(pred, target):
    """Permute complete weight vectors across topics, preserving both role slots."""
    residual = _delta(target) - _delta(pred["frozen"])
    step = _delta(pred["routed"]) - _delta(pred["frozen"])
    # The norm of the panel correction is invariant. Only alignment changes.
    r = residual.reshape(6, -1)
    align = r @ step.reshape(6, -1).T
    layouts = np.asarray(list(permutations(range(6))))
    totals = align[np.arange(6), layouts].sum(axis=1)
    tol = 1e-12 * max(1e-24, float(abs(totals).max()))
    return {
        "assignments": len(totals),
        "no_worse": int((totals >= totals[0] - tol).sum()),
    }


def _score(panel, target):
    pred, mass, weights = panel
    result = {
        "methods": {
            k: _outcomes(p, target, pred["frozen"], mass[k]) for k, p in pred.items()
        },
        "weight_sha": digest(weights),
        "active_sources": np.count_nonzero(weights > 1e-10, axis=1).tolist(),
        "mass": weights.sum(axis=1).tolist(),
    }
    return result


def _verdict(methods):
    base, result = methods["frozen"], methods["routed"]
    best = min(CONTROLS, key=lambda k: methods[k]["effect_error"] or 0.0)
    error = methods[best]["effect_error"]
    gain = None if not error else 1 - result["effect_error"] / error
    checks = {
        "gain": gain is not None and gain >= 0.05,
        "roll": base["roll"] is not None and result["roll"] <= base["roll"],
        "direction": result["correct"] >= base["correct"],
    }
    return {
        "best_control": best,
        "relative_gain": gain,
        "checks": checks,
        "pass": all(checks.values()),
    }


def _retention(history, target):
    old = target[:-2]
    first = np.concatenate(
        [
            h["revisit"][0]["routed"][2 * i : 2 * i + 2]
            for i, h in enumerate(history[:-1])
        ]
    )
    pred = history[-1]["revisit"][0]
    last = pred["routed"][:-2]
    return {
        "count": len(old),
        "immediate": _scores(first, old),
        "final": _scores(last, old),
        "frozen": _scores(pred["frozen"][:-2], old),
        **_transitions(first, last, old),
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
    opened, readings, prefixes = {}, {}, {}
    for part in ("transfer", "revisit"):
        prefixes[part] = split[part][:, 0, :2].copy()
        outputs, _ = _live(
            reader, owner, gen, prefixes[part], sources[part], meta["probe"]
        )
        readings[part] = outputs
        opened[part] = _pilot(reader, outputs)
    router, history = _cycles(reader, anchors, tuning, opened)
    final = history[-1]
    admissions, sessions = {}, []
    for part in opened:
        admissions[part], active = _audit(
            router,
            owner,
            prefixes[part],
            sources[part],
            readings[part],
            meta["probe"],
            final[part],
        )
        sessions.extend(active)

    # Only now open the held responses. The oracle is never an input to _cycles.
    target = split["transfer"][:, :, 2:]
    revisit = split["revisit"][:, :, 2:]
    stages = []
    for h in history:
        panel, mass, _ = h["transfer"]
        stages.append(
            {
                **{k: v for k, v in h.items() if k not in opened},
                "transfer": _outcomes(
                    panel["routed"], target, panel["frozen"], mass["routed"]
                ),
            }
        )
    pred = final["transfer"][0]
    transfer = _score(final["transfer"], target)
    transfer["permutation"] = _permutation(pred, target)
    verdict = _verdict(transfer["methods"])
    if transfer["methods"]["frozen"]["effect_error"] is not None:
        transfer["oracle"] = capacity(
            router._memory._state.errors, _delta(pred["frozen"]), _delta(target)
        )
        require(
            transfer["oracle"]["convex_floor"]
            <= transfer["methods"]["routed"]["effect_error"] + 1e-8,
            "inconsistent hull bound",
        )
    revision = _revision(router, sessions, anchors, tuning, opened, final)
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
    from .mesh_routing_capture import SEEDS, load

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
