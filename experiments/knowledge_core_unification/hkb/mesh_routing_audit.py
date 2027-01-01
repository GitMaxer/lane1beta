"""HKB-12 secondary sensitivity analysis. No parameters feed back to the reader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .contract import require
from .mesh_accumulation import AccumulatingMemory
from .mesh_accumulation_benchmark import _panels
from .mesh_attention import _delta
from .mesh_benchmark import _rows, _scores
from .mesh_capture import CUT, digest
from .mesh_error import ACTIONS, ErrorAttention, _pilot, _sample
from .mesh_error_benchmark import _live
from .mesh_memory import MeshMemory
from .mesh_routing import RoutedReader, _geometry, _inputs, _learn, _project
from .mesh_routing_benchmark import _controls, _verdict
from .mesh_routing_capture import SEEDS, load
from .mesh_selectivity import SelectiveReader, _tuning_panel
from .mesh_selectivity_benchmark import _observations


def _omit(rows, index):
    # A topic is two whole sustain/withdraw pairs.
    start = index * 4
    require(len(rows) % 4 == 0 and 0 <= start < len(rows), "topic index")
    group = rows[start].group
    require(
        all((w.group == group) == (start <= i < start + 4) for i, w in enumerate(rows)),
        "incomplete topic",
    )
    return rows[:start] + rows[start + 4 :]


def _predict(reader, anchors, tuning, opened):
    memory = AccumulatingMemory(reader)
    gen = memory.revise(anchors, expected=memory.generation)
    router = RoutedReader(memory, tuning, expected=gen)
    selector = SelectiveReader(memory, tuning, expected=gen)
    gram, axes = _geometry(memory._state.errors)
    residual = _tuning_panel(memory, tuning)[2]
    fixed = _project(gram, residual.reshape(len(residual), -1).dot(axes.T).mean(axis=0))
    pred, _, w = _controls(router, selector, fixed, *opened)
    return pred, digest(w), router._model.view


def _summary(run, truth, keep=slice(None)):
    pred, _, view = run
    methods = {k: _scores(v[keep], truth[keep]) for k, v in pred.items()}
    return {
        "view": view,
        "error": {k: m["effect_error"] for k, m in methods.items()},
        **_verdict(methods),
    }


def _form_controls(reader, anchors, tuning, opened):
    """Two simple alternatives fitted entirely on the tuning topics.

    The known-role branch uses the held role as privileged information.
    The centroid branch gets only the 64 measured pilot values at test.
    """
    memory = AccumulatingMemory(reader)
    memory.revise(anchors, expected=memory.generation)
    state = memory._state
    keys, _, residual, _, _ = _tuning_panel(memory, tuning)
    # _tuning_panel sorts observations by source. Restore the authored role
    # association after sorting without using source identities as features.
    by_source = {w.source: i % 2 for i, w in enumerate(tuning[::2])}
    roles = np.asarray([by_source[s] for s in sorted(by_source)])
    gram, axes = _geometry(state.errors)
    steps = np.tensordot(state.weights(keys), state.errors, axes=1)
    centers, mix, gains = [], [], []
    for role in (0, 1):
        keep = roles == role
        centers.append(keys[keep].mean(axis=0))
        mix.append(_project(gram, residual[keep].mean(axis=0).ravel() @ axes.T))
        energy = float(np.sum(steps[keep] ** 2))
        dot = float(np.sum(residual[keep] * steps[keep]))
        gains.append(float(np.clip(dot / energy, 0, 1)) if energy > 0 else 0.0)
    query, base = opened
    inferred = np.linalg.norm(query[:, None] - np.stack(centers), axis=2).argmin(axis=1)
    known = np.arange(len(query)) % 2
    prediction = {}
    for branch, role in (("centroid", inferred), ("privileged", known)):
        for method, weights in (
            ("mix", np.stack(mix)[role]),
            ("gain", state.weights(query) * np.asarray(gains)[role, None]),
        ):
            out = base.copy()
            out[:, 0] += np.tensordot(weights, state.errors, axes=1)
            prediction[branch + "_" + method] = out
    return prediction, {
        "count": len(query),
        "identified": int((inferred == known).sum()),
        "tuning_gains": gains,
        "tuning_mass": np.sum(mix, axis=1).tolist(),
    }


def _form_scores(controls, target, original):
    prediction, stats = controls
    methods = {k: _scores(v, target) for k, v in prediction.items()}
    cost = {}
    for name, p in {**prediction, "routed": original[0]["routed"]}.items():
        cost[name] = (
            np.sum((_delta(p) - _delta(target)) ** 2, axis=(1, 2)).reshape(-1, 2).sum(1)
        )
    stats["methods"] = methods
    stats["routed_better_topics"] = {
        k: int((cost["routed"] < cost[k]).sum()) for k in prediction
    }
    return stats


def _fixed_routes(reader, anchors, tuning, prefixes, pilots):
    """Post-hoc equal-depth profiles. No sessions and no admission decisions.

    Freeze one route for all support, calibration and query decodes. Refit
    the error dictionary and mapping for it without any query responses.
    """
    memory = AccumulatingMemory(reader)
    memory.revise(anchors, expected=memory.generation)
    keys, _, _, groups, _ = _tuning_panel(memory, tuning)

    def paired(rows):
        pairs = sorted(
            zip(rows[::2], rows[1::2], strict=True), key=lambda p: p[0].source
        )
        return (
            np.stack([a.array()[:2] for a, _ in pairs]),
            np.stack([a.array()[2:] - b.array()[2:] for a, b in pairs]),
        )

    support_z, support_y = paired(anchors)
    tune_z, tune_y = paired(tuning)
    model = reader._model
    result = {}
    for action, route in zip(ACTIONS, model.routes, strict=True):

        def decode(z, route=route):
            return np.stack([model.decode(_sample(p, route))[0] for p in z])

        errors = support_y - _delta(decode(support_z))
        gram, axes = _geometry(errors)
        base = decode(tune_z)
        x = _inputs(keys, base, axes)
        y = (tune_y - _delta(base)).reshape(len(keys), -1) @ axes.T
        mapping = _learn(x, y, groups, gram)
        frozen = decode(prefixes)
        scores = mapping.scores(_inputs(pilots, frozen, axes))
        w = np.stack([_project(gram, s) for s in scores])
        routed = frozen.copy()
        routed[:, 0] += np.tensordot(w, errors, axes=1)
        result[action] = (len(route), frozen, routed)
    return result


def audit(data, meta, reference):
    split, sources, groups = _panels(data, meta, tune=12, transfer=12)
    owner = meta["owner"]
    base = MeshMemory(owner, 256, CUT, 5, rms=True)
    gen = base.revise(_rows(data, meta), expected=base.generation)
    reader = ErrorAttention(base, owner, CUT, expected=gen)
    anchors, tuning = (
        _observations(p, split[p], sources[p], groups[p], owner)
        for p in ("support", "tune")
    )
    outputs, _ = _live(
        reader,
        owner,
        gen,
        split["transfer"][:, 0, :2].copy(),
        sources["transfer"],
        meta["probe"],
    )
    opened = _pilot(reader, outputs)
    original = _predict(reader, anchors, tuning, opened)
    form_controls = _form_controls(reader, anchors, tuning, opened)
    require(
        reference["seed"] == meta["seed"]
        and reference["mesh_sha"] == meta["mesh_sha"]
        and original[1] == reference["transfer"]["weight_sha"],
        "different primary trial",
    )
    drop_support = [
        _predict(reader, _omit(anchors, i), tuning, opened) for i in range(4)
    ]
    drop_tune = [_predict(reader, anchors, _omit(tuning, i), opened) for i in range(6)]
    profiles = _fixed_routes(
        reader, anchors, tuning, split["transfer"][:, 0, :2].copy(), opened[0]
    )
    truth = split["transfer"][:, :, 2:]
    result = {
        "seed": meta["seed"],
        "mesh_sha": meta["mesh_sha"],
        "weight_sha": original[1],
        "original": _summary(original, truth),
        "form_controls": _form_scores(form_controls, truth, original),
        "calibration": {
            action: {
                mode: {**vars(gate), "passed": bool(gate.passed)}
                for (key, mode), gate in reader._gates.items()
                if key == action
            }
            for action in (*ACTIONS, "policy")
        },
        "fixed_routes": {
            name: {
                "blocks": n,
                "frozen": _scores(raw, truth),
                "routed": _scores(pred, truth),
            }
            for name, (n, raw, pred) in profiles.items()
        },
        "drop_support": [_summary(run, truth) for run in drop_support],
        "drop_tune": [_summary(run, truth) for run in drop_tune],
        "drop_transfer": [
            _summary(original, truth, np.arange(12) // 2 != i) for i in range(6)
        ],
        "by_form": [_summary(original, truth, slice(i, None, 2)) for i in range(2)],
    }
    for k, value in result["original"]["error"].items():
        recorded = reference["transfer"]["methods"][k]["effect_error"]
        require(
            value == recorded
            or (
                value is not None
                and recorded is not None
                and abs(value - recorded) < 1e-12
            ),
            "primary score drift",
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    primary = json.loads(args.reference.read_text(encoding="utf-8"))
    results = []
    for seed, ref in zip(SEEDS, primary["records"], strict=True):
        data, meta = load(args.traces / f"mesh-{seed}.npz")
        require(meta["seed"] == seed, "owner mismatch")
        row = audit(data, meta, ref)
        results.append(row)
        print(
            seed,
            {
                k: sum(r["pass"] for r in row[k])
                for k in ("drop_support", "drop_tune", "drop_transfer")
            },
            flush=True,
        )
    args.out.write_text(
        json.dumps({"records": results}, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
