"""HKB-13. Prospective admission, exact support recall and paraphrase retention."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .contract import require
from .mesh_accumulation import AccumulatingMemory
from .mesh_accumulation_benchmark import _panels, _transitions
from .mesh_admission import TASKS, verified_reader
from .mesh_attention import MetabolicState, _delta
from .mesh_benchmark import _rows, _scores
from .mesh_capture import CUT, digest
from .mesh_error import ErrorAttention, _pilot
from .mesh_error_benchmark import _live
from .mesh_memory import MeshMemory
from .mesh_retention import RetainedReader
from .mesh_retention_capture import SEEDS, load
from .mesh_routing import RoutedReader
from .mesh_routing_benchmark import _routes
from .mesh_selectivity_benchmark import _observations

HELD = ("transfer", "revisit")


def _gate(g):
    return {**vars(g), "passed": bool(g.passed)}


def _profile(reader):
    profile = reader._profile
    return {
        "action": profile.action,
        "blocks": profile.blocks,
        "channel_status": reader._status,
        "comparisons": [
            {"action": a, "blocks": n, "ratios": r} for a, n, r in profile.comparisons
        ],
        "cal": {m: _gate(reader.calibration(profile.action, m)) for m in TASKS},
        "verify": {m: _gate(reader.calibration("policy", m)) for m in TASKS},
    }


def _routed(memory, tuning, opened):
    """HKB-12 on the corresponding raw route, before admission."""
    router = RoutedReader(memory, tuning, expected=memory.generation)
    result = {}
    for part in HELD:
        keys, base = opened[part]
        w, _ = _routes(router, keys, base)
        pred = base.copy()
        pred[:, 0] += np.tensordot(w, memory._state.errors, axes=1)
        result[part] = pred
    return result


def _open(reader, prefixes, sources, probe):
    readings, opened = {}, {}
    for part, z in prefixes.items():
        out, _ = _live(
            reader, reader._owner, reader._generation, z, sources[part], probe
        )
        readings[part] = out
        opened[part] = _pilot(reader, out)
    return readings, opened


def _admitted(out):
    return len(out.forecasts) == 2 and all(
        f.status == "inferred" for f in out.forecasts
    )


def _cycles(reader, anchors, tuning, verification, opened):
    """Only physical support, tuning and verification labels are available."""
    memory = AccumulatingMemory(reader)
    history = []
    for end in range(4, len(anchors) + 1, 4):
        memory.revise(anchors[end - 4 : end], expected=memory.generation)
        packet = memory.checkpoint()
        memory = AccumulatingMemory.restore(reader, packet, expected=memory.generation)
        require(memory.checkpoint() == packet, "checkpoint drift")
        model = RetainedReader(
            memory, anchors[:end], tuning, verification, expected=memory.generation
        )
        count = end // 2
        keys, base = opened["support"]
        recall, _, weights = model._predict(keys[:count], base[:count])
        target = np.stack(
            [
                a.array()[2:] - b.array()[2:]
                for a, b in zip(anchors[:end:2], anchors[1:end:2], strict=True)
            ]
        )
        err = np.max(abs(_delta(recall) - target), axis=(1, 2))
        require(np.array_equal(weights.sum(1), np.ones(count)), "missing support")
        prior = model._prior
        history.append(
            {
                "summary": {
                    "pairs": count,
                    "support_error": float(err.max()),
                    "old_support_error": float(err[:-2].max(initial=0)),
                    "checkpoint_bytes": len(packet),
                    "arrays_bytes": sum(
                        a.nbytes
                        for a in (
                            prior.projection,
                            prior.offset,
                            prior.basis,
                            model._codes,
                        )
                    ),
                    "prior_sha": prior.seal(),
                    "reader_sha": model.generation,
                    "correction_passed": bool(model.correction_passed),
                    "correction_gates": dict(
                        zip(
                            ("sustain", "effect"),
                            map(_gate, model._checks),
                            strict=True,
                        )
                    ),
                },
                **{part: model._predict(*opened[part]) for part in HELD},
            }
        )
    require(len({h["summary"]["prior_sha"] for h in history}) == 1, "readout drift")
    return model, history


def _audit(model, part, readings, prefixes, sources, probe, final):
    """Replay exact budget transitions, including refusal and empty resumes."""
    reader = model._memory._reader
    states = {k: MetabolicState(**arm["state"]) for k, arm in probe["arms"].items()}
    sessions, statuses = [], []
    pred, _, weights = final[part]
    for i, (z, src, ref) in enumerate(
        zip(prefixes[part], sources[part], readings[part], strict=True)
    ):
        s = model.capture(reader._owner, CUT, z, src, expected=model.generation)
        sessions.append(s)
        empty = s.advance(states["empty"], expected_pin=s.pin)
        require(
            empty.status == "deferred"
            and not empty.base.measured
            and empty.proposal is None,
            "energy debt",
        )
        low = s.advance(states["atp"], expected_pin=s.pin)
        ado = s.advance(states["ado"], expected_pin=s.pin)
        require(low == ado and len(low.base.measured) == 8, "budget mismatch")
        if len(ref.measured) > 8:
            require(
                low.status == "pending" and low.proposal is low.local_mass is None,
                "unfunded correction",
            )
        ready = s.advance(states["normal"], expected_pin=s.pin)
        require(ready.base == ref, "changed sensor")
        if not _admitted(ref):
            require(
                ready.status == "base_refusal"
                and ready.proposal is ready.local_mass is None,
                "overrode refusal",
            )
        elif not model.correction_passed:
            require(
                ready.status == "correction_refusal"
                and ready.proposal is ready.local_mass is None,
                "unverified correction",
            )
        elif ready.status == "abstained":
            require(
                ready.proposal is None
                and np.array_equal(pred[i, 0], ref.forecasts[0].frames),
                "missing correction",
            )
        else:
            f = ready.proposal
            require(
                ready.status == "diagnostic"
                and f.status == "unqualified"
                and f.factual_authority is None
                and not f.execution_permitted
                and abs(ready.local_mass - weights[i].sum()) <= 1e-12
                and np.allclose(f.frames, pred[i, 0], atol=1e-10, rtol=0),
                "diagnostic drift",
            )
        statuses.append(ready.status)
    return {
        "count": len(statuses),
        "admitted": sum(map(_admitted, readings[part])),
        "proposals": statuses.count("diagnostic"),
        "statuses": dict(Counter(statuses)),
        "base_statuses": dict(
            Counter(
                f.context + "." + f.status
                for out in readings[part]
                for f in out.forecasts
            )
        ),
        "mean_blocks": float(np.mean([len(o.measured) for o in readings[part]])),
        "low_pending": sum(len(o.measured) > 8 for o in readings[part]),
    }, sessions


def _revision(model, sessions, anchors, tuning, verification, opened, final):
    """Revoke one whole topic. Old reads die, remaining supports stay exact."""
    memory = model._memory
    tickets = memory.receipts()
    reduced = memory.revise(
        revoke=tuple(tickets[w.source] for w in anchors[-4::2]),
        expected=memory.generation,
    )
    require(
        not model.current()
        and all(
            s.advance(MetabolicState(1.0, 0.0), expected_pin=s.pin).status == "stale"
            for s in sessions
        ),
        "stale session leak",
    )
    partial = RetainedReader(
        memory, anchors[:-4], tuning, verification, expected=reduced
    )
    after = partial._predict(*opened["support"])[0]
    target = np.stack(
        [
            a.array()[2:] - b.array()[2:]
            for a, b in zip(anchors[::2], anchors[1::2], strict=True)
        ]
    )
    error = np.max(abs(_delta(after) - target), axis=(1, 2))
    restored = memory.revise(anchors[-4:], expected=reduced)
    fresh = RetainedReader(memory, anchors, tuning, verification, expected=restored)
    require(
        not partial.current()
        and fresh.generation != model.generation
        and fresh._checks == model._checks,
        "revision drift",
    )
    for p in HELD:
        for x, y in zip(fresh._predict(*opened[p]), final[p], strict=True):
            require(np.array_equal(x, y), "restoration drift")
    return {
        "stale_sessions": len(sessions),
        "restored_exact": True,
        "remaining_max_error": float(error[:-2].max()),
        "removed_changed": int((error[-2:] > 1e-9).sum()),
    }


def _retention(history, original, truth):
    target = truth[:-2]
    first = np.concatenate(
        [h["revisit"][0][2 * i : 2 * i + 2] for i, h in enumerate(history[:-1])]
    )
    last = history[-1]["revisit"][0][:-2]
    return {
        "count": len(target),
        "original": _scores(original[:-2], target),
        "immediate": _scores(first, target),
        "final": _scores(last, target),
        **_transitions(first, last, target),
    }


def _verdict(methods, admissions, retention, stages, revision):
    r, old = methods["retained"], methods["hkb09"]
    immediate = retention["immediate"]["effect_error"]
    before = retention["original"]["effect_error"]
    after = retention["final"]["effect_error"]
    other = methods["hkb12"]["effect_error"]
    gain = None if not other else 1 - r["effect_error"] / other
    checks = {
        "transfer_admission": admissions["transfer"]["admitted"] >= 10,
        "revisit_admission": admissions["revisit"]["admitted"] >= 7,
        "direction": r["correct"] >= old["correct"],
        "trajectory": old["roll"] is not None and r["roll"] <= old["roll"],
        "exact": max(
            [revision["remaining_max_error"]] + [h["support_error"] for h in stages]
        )
        <= 1e-9,
        "vs_first": after is not None and after <= 1.05 * immediate,
        "vs_original": after is not None and after <= 1.05 * before,
    }
    # Keep raw admission, diagnostic availability and pre-admission quality separate.
    ready = (
        admissions["transfer"]["proposals"] >= 10
        and admissions["revisit"]["proposals"] >= 7
    )
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "gain_vs_hkb12": gain,
        "effect_goal": gain is not None and gain >= 0.05,
        "proposal_coverage": ready,
        "usable_pass": all(checks.values()) and ready,
    }


def _score(methods, truth, reads, audit, mass):
    original = methods["hkb09"]
    stats = {}
    baseline = np.sum((_delta(original) - _delta(truth)) ** 2, axis=(1, 2))
    for name, pred in methods.items():
        change = np.sum((_delta(pred) - _delta(truth)) ** 2, axis=(1, 2)) - baseline
        stats[name] = {
            **_scores(pred, truth),
            **_transitions(original, pred, truth),
            "helped": int((change < 0).sum()),
            "harmed": int((change > 0).sum()),
            "unchanged": int((change == 0).sum()),
        }
    admitted = np.asarray([_admitted(out) for out in reads])
    chosen = methods["retained"] if audit["proposals"] else methods["fixed"]
    return {
        "methods": stats,
        "local_mass": mass.tolist(),
        "local_changed": int(
            np.any(methods["retained"] != methods["prior"], axis=(1, 2, 3)).sum()
        ),
        "admitted_scores": _scores(chosen[admitted], truth[admitted])
        if admitted.any()
        else None,
    }


def evaluate(data, meta):
    split, sources, groups = _panels(data, meta, tune=12, transfer=12, verify=8)
    owner = meta["owner"]
    base = MeshMemory(owner, 256, CUT, 5, rms=True)
    gen = base.revise(_rows(data, meta), expected=base.generation)
    anchors, tuning, verification = (
        _observations(p, split[p], sources[p], groups[p], owner)
        for p in ("support", "tune", "verify")
    )
    prefixes = {p: split[p][:, 0, :2].copy() for p in (*HELD, "support")}
    original = ErrorAttention(base, owner, CUT, expected=gen)
    old_reads, old = _open(original, prefixes, sources, meta["probe"])
    old_m = AccumulatingMemory(original)
    old_m.revise(anchors, expected=old_m.generation)
    reference = _routed(old_m, tuning, old)
    reader = verified_reader(base, owner, CUT, verification, expected=gen)
    readings, opened = _open(reader, prefixes, sources, meta["probe"])
    model, history = _cycles(reader, anchors, tuning, verification, opened)
    final = history[-1]
    matched = _routed(model._memory, tuning, opened)
    admissions, sessions, methods = {}, {}, {}
    for part in HELD:
        info, sessions[part] = _audit(
            model, part, readings, prefixes, sources, meta["probe"], final
        )
        info["old_admitted"] = sum(map(_admitted, old_reads[part]))
        info["old_mean_blocks"] = float(
            np.mean([len(o.measured) for o in old_reads[part]])
        )
        admissions[part] = info
        pred, global_only, _ = final[part]
        raw = opened[part][1]
        methods[part] = {
            "hkb09": old[part][1],
            "hkb12": reference[part],
            "fixed": raw,
            "matched12": matched[part],
            "prior": global_only,
            "retained": pred,
        }
        require(
            all(
                np.array_equal(methods[part][m][:, 1], raw[:, 1])
                for m in ("matched12", "prior", "retained")
            ),
            "withdrawal drift",
        )
    revision = _revision(
        model,
        sessions["transfer"] + sessions["revisit"],
        anchors,
        tuning,
        verification,
        opened,
        final,
    )
    require(
        original.current() and reader.current() and base.generation == gen,
        "reader drift",
    )

    # Held targets first enter the computation here, after the restoration check.
    target = {p: split[p][:, :, 2:] for p in HELD}
    stages = []
    for h in history:
        stages.append(
            {
                **h["summary"],
                **{p: _scores(h[p][0], target[p]) for p in HELD},
                "prediction_sha": digest(np.concatenate([h[p][0] for p in HELD])),
            }
        )
    scores = {
        p: _score(methods[p], target[p], readings[p], admissions[p], final[p][2].sum(1))
        for p in HELD
    }
    retention = _retention(history, old["revisit"][1], target["revisit"])
    return {
        "seed": meta["seed"],
        "mesh_sha": meta["mesh_sha"],
        "ticks": meta["ticks"],
        "rollback_exact": meta["rollback_exact"],
        "torch": meta["torch"],
        "numpy": meta["numpy"],
        "silent_ticks": sum(s == 0 for w in meta["witnesses"] for s in w["spikes"]),
        "silent_mesh": int(np.all(data == 0, axis=-1).sum()),
        "profile": _profile(reader),
        "admissions": admissions,
        "stages": stages,
        "exact_restarts": len(history),
        "revision": revision,
        "retention": retention,
        **scores,
        **_verdict(
            scores["transfer"]["methods"], admissions, retention, stages, revision
        ),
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
        print(
            seed,
            report["pass"],
            report["usable_pass"],
            report["gain_vs_hkb12"],
            flush=True,
        )
    result = {
        "records": reports,
        **{
            k: all(r[k] for r in reports)
            for k in ("pass", "usable_pass", "effect_goal")
        },
    }
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
