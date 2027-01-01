"""HKB-13. Incremental parity and intervention on all subsets of four topics.

No held labels enter either the stream or the choice of subsets. The empty
subset is a diagnostic projection only. Never score it as a live proposal.
"""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .contract import require
from .mesh_accumulation import AccumulatingMemory
from .mesh_accumulation_benchmark import _panels
from .mesh_admission import verified_reader
from .mesh_attention import MODES, MetabolicState, _delta
from .mesh_benchmark import _rows, _scores
from .mesh_capture import CUT, digest
from .mesh_dynamics import relative
from .mesh_memory import MeshMemory, direct
from .mesh_retention import RetainedReader
from .mesh_retention_benchmark import HELD, _open
from .mesh_retention_capture import SEEDS, load
from .mesh_retention_stream import RetentionStream
from .mesh_selectivity_benchmark import _observations


def _compare(reader, anchors, tuning, verification, opened):
    """Count frozen-reader openings, including initial fit and re-verification."""
    reference = AccumulatingMemory(reader)
    with patch.object(reader, "capture", wraps=reader.capture) as calls:
        live = RetentionStream(reader, tuning)
        startup = calls.call_count
    stages = []
    previous = None
    size = 0
    for end in (4, 8, 12, 16, 12, 16):
        rows = anchors[size:end]
        removed = anchors[end:size:2]
        revoke = tuple(reference.receipts()[w.source] for w in removed)
        with patch.object(reader, "capture", wraps=reader.capture) as calls:
            gen = reference.revise(rows, revoke=revoke, expected=reference.generation)
            cold = RetainedReader(
                reference, anchors[:end], tuning, verification, expected=gen
            )
            cold_calls = calls.call_count
        with patch.object(reader, "capture", wraps=reader.capture) as calls:
            live.revise(
                rows, revoke=revoke, verification=verification, expected=live.generation
            )
            warm_calls = calls.call_count
        current = live.reader
        packet = live.checkpoint()
        with patch.object(reader, "capture", wraps=reader.capture) as calls:
            resumed = RetentionStream.restore(
                reader, tuning, verification, packet, expected=live.generation
            )
            touched = {call.args[3] for call in calls.call_args_list}
        require(
            touched.isdisjoint(w.source for w in anchors)
            and resumed.checkpoint() == packet
            and resumed.reader.generation == current.generation,
            "checkpoint replay or drift",
        )
        require(
            current.generation == cold.generation
            and current._checks == cold._checks
            and current._memory.checkpoint() == reference.checkpoint(),
            "unequal compiled readers",
        )
        if previous is not None:
            require(
                previous.advance(
                    MetabolicState(1.0, 0.0), expected_pin=previous.pin
                ).status
                == "stale",
                "outdated session",
            )
        predictions = []
        for part in HELD:
            actual = current._predict(*opened[part])
            expected = cold._predict(*opened[part])
            for new, old in zip(actual, expected, strict=True):
                require(np.array_equal(new, old), "prediction or weight drift")
            predictions.append(actual[0])
        stages.append(
            {
                "pairs": end // 2,
                "stream_bytes": len(packet),
                "memory_bytes": len(reference.checkpoint()),
                "restart_reads": calls.call_count,
                "cold_reads": cold_calls,
                "incremental_reads": warm_calls,
                "reader_sha": current.generation,
                "prediction_sha": digest(np.concatenate(predictions)),
                "correction_passed": bool(current.correction_passed),
            }
        )
        previous = current.capture(
            reader._owner,
            CUT,
            anchors[0].array()[:2],
            "audit",
            expected=current.generation,
        )
        size = end
    require(
        stages[2]["prediction_sha"] == stages[4]["prediction_sha"]
        and stages[3]["prediction_sha"] == stages[5]["prediction_sha"],
        "revoke drift",
    )
    return current, {
        "stages": stages,
        "startup_reads": startup,
        "exact_builds": len(stages),
        "cold_reads": sum(s["cold_reads"] for s in stages),
        "incremental_reads": startup + sum(s["incremental_reads"] for s in stages),
    }


def _subsets(reader, anchors, tuning, verification, opened):
    """Gray-code walk. One topic changes between consecutive nonempty subsets."""
    stream = RetentionStream(reader, tuning)
    previous = 0
    effects = {p: {} for p in HELD}
    qualified = []
    for i in range(1, 16):
        mask = i ^ (i >> 1)
        change = mask ^ previous
        offset = 4 * (change.bit_length() - 1)
        topic = anchors[offset : offset + 4]
        if mask & change:
            rows, revoke = topic, ()
        else:
            tickets = stream.receipts()
            rows, revoke = (), tuple(tickets[w.source] for w in topic[::2])
        stream.revise(
            rows, revoke=revoke, verification=verification, expected=stream.generation
        )
        model = stream.reader
        require(len(stream.receipts()) == 2 * mask.bit_count(), "subset membership")
        qualified.append(bool(model.correction_passed))
        for part in HELD:
            pred, prior, _ = model._predict(*opened[part])
            effects[part].setdefault(0, prior)
            require(np.array_equal(effects[part][0], prior), "prior depends on support")
            effects[part][mask] = pred
        previous = mask
    return effects, sum(qualified)


def _contributions(values):
    """Exact mean marginal decrease of squared error over all 24 orders."""
    baseline = float(values[0])
    marginal = []
    for order in permutations(range(4)):
        row = np.zeros(4)
        mask = 0
        for topic in order:
            new = mask | 1 << topic
            row[topic] = values[mask] - values[new]
            mask = new
        marginal.append(row)
    changes = np.asarray(marginal)
    average = changes.mean(axis=0)
    require(
        np.isclose(average.sum(), baseline - values[15], rtol=1e-10, atol=1e-14),
        "contribution sum",
    )
    return {
        "mean_marginal_reduction": average.tolist(),
        "better_on_addition": (changes > 0).sum(axis=0).tolist(),
        "worse_on_addition": (changes < 0).sum(axis=0).tolist(),
        "orders": len(changes),
        "monotone_orders": int(np.all(changes >= 0, axis=1).sum()),
    }


def _score(effects, target):
    y = _delta(target)
    norm = float(np.sum(y * y))
    require(norm > 1e-24, "silent effect panel")
    losses = np.asarray(
        [np.sum((_delta(effects[m]) - y) ** 2, axis=(1, 2)) for m in range(16)]
    )
    values = losses.sum(axis=1) / norm
    return {
        "pairs": len(y),
        "subsets": len(values),
        "prior_error": _scores(effects[0], target)["effect_error"],
        "full_error": _scores(effects[15], target)["effect_error"],
        "helped": int((losses[15] < losses[0]).sum()),
        "harmed": int((losses[15] > losses[0]).sum()),
        "unchanged": int((losses[15] == losses[0]).sum()),
        "better_than_prior": int((values[1:] < values[0]).sum()),
        "squared_error_reduction": float(values[0] - values[15]),
        **_contributions(values),
    }


def _channel_diagnostics(model, split, sources, probe):
    """Post-trial error audit against identical, full-input references.

    This comparison cannot change the mandatory original channel gate.
    'direct' and 'persistence' have access to the full 256-D frames.
    """
    reader = model._memory._reader
    memory = reader._memory
    prefixes = {p: split[p][:, 0, :2].copy() for p in ("cal", "verify")}
    _, opened = _open(reader, prefixes, sources, probe)
    result = {}
    for part, (keys, raw) in opened.items():
        revised = model._predict(keys, raw)[0]
        result[part] = {}
        for j, mode in enumerate(MODES):
            rows = memory.snapshot(
                reader._owner, mode, reader._cut, expected=reader._generation
            )
            fit = np.stack([r.array() for r in rows if r.partition == "fit"])
            channel = memory.channel(mode)
            query = prefixes[part]
            actual = split[part][:, j, 2:]
            controls = {
                "persistence": relative(query[:, 1:2], actual),
                "mean": relative(fit[:, 2:].mean(axis=0), actual),
                "direct": relative(direct(fit, query), actual),
            }
            errors = {
                "channel": relative(channel.path.predict(query), actual),
                "route": relative(raw[:, j], actual),
                "corrected": relative(revised[:, j], actual),
            }
            if part == "cal":
                require(
                    np.allclose(
                        [errors["channel"], *controls.values()],
                        channel.validation,
                        rtol=1e-8,
                        atol=1e-12,
                    ),
                    "channel audit mismatch",
                )
            # A silent target has no relative error and no winning control.
            valid = [name for name, value in controls.items() if value is not None]
            best = min(valid, key=controls.get, default=None)
            denom = controls.get(best)
            result[part][mode] = {
                "count": len(actual),
                "controls": controls,
                "errors": errors,
                "best": best,
                "gain": {
                    k: 1 - v / denom if denom else None for k, v in errors.items()
                },
                "original_status": channel.status,
            }
    return result


def evaluate(data, meta):
    split, sources, groups = _panels(data, meta, tune=12, transfer=12, verify=8)
    owner = meta["owner"]
    base = MeshMemory(owner, 256, CUT, 5, rms=True)
    gen = base.revise(_rows(data, meta), expected=base.generation)
    anchors, tuning, verification = (
        _observations(p, split[p], sources[p], groups[p], owner)
        for p in ("support", "tune", "verify")
    )
    reader = verified_reader(base, owner, CUT, verification, expected=gen)
    prefixes = {p: split[p][:, 0, :2].copy() for p in HELD}
    _, opened = _open(reader, prefixes, sources, meta["probe"])
    model, parity = _compare(reader, anchors, tuning, verification, opened)
    predictions, checks = _subsets(reader, anchors, tuning, verification, opened)
    require(reader.current() and base.generation == gen, "changed frozen reader")
    return {
        "seed": meta["seed"],
        "mesh_sha": meta["mesh_sha"],
        "parity": parity,
        "channel_diagnostics": _channel_diagnostics(
            model, split, sources, meta["probe"]
        ),
        "subsets_passing_correction_check": checks,
        **{p: _score(predictions[p], split[p][:, :, 2:]) for p in HELD},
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
        reports.append(evaluate(data, meta))
    args.out.write_text(
        json.dumps(reports, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
