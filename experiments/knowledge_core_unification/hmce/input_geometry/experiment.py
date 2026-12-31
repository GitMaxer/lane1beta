"""Source-disjoint native input comparison, with no writes to the organism or HKB."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .collect import SEEDS, receipt
from .context import Reader, ScopeMap
from .corpus import PIN, concepts, context_rows, records, source
from .geometry import STATES, D, Geometry, admitted, calibrate, rank, unit
from .sensory import Stimulus


def batch(data):
    parts = np.split(data["parts"], np.cumsum(data["parts_sizes"])[:-1])
    tokens = np.split(data["tokens"], np.cumsum(data["tokens_sizes"])[:-1])
    return [Stimulus(*r) for r in zip(data["pooled"], tokens, parts, strict=True)]


def counts(y, order, raw, states, accept, top2):
    known = y >= 0
    axis = order[:, 0]
    hit = known & (axis == y // STATES) & raw
    joint = hit & (states == y % STATES)
    return {
        "n": int(known.sum()),
        "top1": int(hit.sum()),
        "top2": int((known & top2).sum()),
        "polarity": int((known & (states == y % STATES)).sum()),
        "joint": int(joint.sum()),
        "correct": int((joint & accept).sum()),
        "wrong": int((known & ~joint & accept).sum()),
        "abstain": int((known & ~accept).sum()),
        "unsurveyed": int((~known).sum()),
        "unsurveyed_open": int((~known & accept).sum()),
    }


def measure(y, axis, states, accept, splits):
    order, _, gap = rank(axis)
    valid = gap > 1e-7
    # Ties at the boundary do not receive arbitrary top-k credit.
    target = axis[np.arange(len(y)), np.maximum(y, 0) // STATES]
    top2 = (axis >= target[:, None] - 1e-7).sum(1) <= 2
    result = {
        name: counts(y[m], order[m], valid[m], states[m], accept[m], top2[m])
        for name, m in splits.items()
    }
    for name in ("held", "new", "rewrite"):
        ix = np.flatnonzero(splits[name] & (y >= 0))
        ix = ix[np.argsort(y[ix])]
        if not np.array_equal(y[ix], np.arange(D * STATES)):
            raise ValueError("unbalanced evaluation panel")
        hits = (valid[ix] & (order[ix, 0] == y[ix] // STATES)).reshape(D, STATES)
        result[name]["all_polarities"] = int(hits.all(1).sum())
        if name == "held":
            prior = hits
        else:
            result[name]["both_phrases"] = int((prior & hits).sum())
    return result


def joint_control(x, y, groups, train, cal, splits, mode):
    if mode == "lexical":
        head = concepts.fit(
            x[train], y[train], groups[train], x[cal], y[cal], "lexical1536"
        )
        size = head.coef.nbytes
    else:
        head = source.fit(x[train], y[train], groups[train], x[cal], y[cal])
        size = head.weights.nbytes
    s = head.score(x)
    order, value, gap = rank(s)
    take = np.zeros(len(y), bool)
    if head.threshold is not None:
        take = (value >= head.threshold[0]) & (gap >= head.threshold[1])
    result = measure(
        y, s.reshape(-1, D, STATES).max(2), order[:, 0] % STATES, take, splits
    )
    return {"bytes": size, "calibrated": head.threshold is not None, "scores": result}


def state_choice(b):
    order, _, gap = rank(b)
    return np.where(gap > 1e-7, order[:, 0], -1)


def paired_positions(labels, splits):
    indices = []
    for name in ("held", "new"):
        idx = np.flatnonzero(splits[name] & (labels >= 0))
        indices.append(idx[np.argsort(labels[idx])])
    a, b = indices

    def measure_angles(x):
        # Same scope, same category versus a different category within the same axis family.
        x = unit(x.astype(float))
        other = np.roll(b.reshape(-1, 8, STATES), 1, axis=1).ravel()
        return {
            key: round(float(np.mean((x[a] * x[j]).sum(1))), 6)
            for key, j in (("matching", b), ("other", other))
        }

    return measure_angles


def context_trial(cues, items, partition, label, state, groups, y, splits, maps):
    def take(m):
        return [cues[i] for i in np.flatnonzero(m)]

    switch = take(splits["switch"])
    for a, b in zip(switch[::2], switch[1::2], strict=True):
        if sorted(t.tobytes() for t in a.tokens) != sorted(
            t.tobytes() for t in b.tokens
        ):
            raise AssertionError("switch changed sensory multiset")
    train = partition == "context"
    frames = np.array([r["frame"] for r in items if r["split"] == "context"])
    cal = splits["cal"]
    topic = maps["extra_tree"].calibrated(take(cal), y[cal], groups[cal])
    dual = replace(maps["extra_tree"], retain_length=True).calibrated(
        take(cal), y[cal], groups[cal], intersection=True
    )
    supplementary = partition == "extra"
    witness = Geometry.fit(
        take(supplementary),
        label[supplementary],
        state[supplementary],
        groups[supplementary],
    )
    results = {}
    for ordered in (False, True):
        stance = ScopeMap.fit(
            take(train), state[train], frames, groups[train], ordered=ordered
        )
        if not stance.fit_groups <= maps["tree"].fit_groups:
            raise ValueError("foreign scope supervision")
        variants = {"unordered": Reader(topic, stance)}
        if ordered:
            variants = {
                "temporal": Reader(topic, stance),
                "consensus": Reader(topic, stance, (maps["tree"], witness)),
                "dual_temporal": Reader(dual, stance),
            }
        for key, reader in variants.items():
            a, b, ok = reader.read(cues)
            summary = measure(y, a, state_choice(b), ok, splits)
            choices = state_choice(b[splits["switch"]])
            pairs = (choices == state[splits["switch"]]).reshape(-1, 2).all(1)
            summary["switch"]["both_orders"] = int(pairs.sum())
            size = (
                topic.parameter_bytes
                + stance.parameter_bytes
                + sum(m.parameter_bytes for m in reader.witnesses)
            )
            results[key] = {
                "bytes": size,
                "calibrated": (
                    topic.gate is not None
                    if key != "dual_temporal"
                    else dual.gate.angular is not None
                    and dual.gate.magnitude is not None
                ),
                "scores": summary,
            }
    return results


def trial(path, seed, items):
    with np.load(path / f"{seed}.npz", allow_pickle=False) as data:
        if data["receipt"].item() != receipt(items) or data["seed"].item() != seed:
            raise ValueError("foreign input observations")
        cues = batch(data)
        controls = {
            "stock64": unit(data["pooled"].astype(float)),
            "ordered256": data["ordered"],
            "lexical": data["lexical"],
        }
    groups = np.array([r["group"] for r in items])
    label = np.array([r.get("axis", -1) for r in items])
    state = np.array([r["state"] for r in items])
    y = np.where((label < 0) | (state < 0), -1, label * STATES + state)
    partition = np.array([r["split"] for r in items])
    splits = {
        name: partition == name
        for name in ("cal", "held", "new", "rewrite", "switch", "mention")
    }
    cal = splits["cal"]
    evaluation = set(groups[~np.isin(partition, ["fit", "extra", "cal", "context"])])
    if evaluation.intersection(groups[cal]):
        raise ValueError("calibration leakage")
    result = {}
    maps = {}
    angles = paired_positions(y, splits)
    for extra in (False, True):
        train = (partition == "fit") | ((partition == "extra") & extra)
        if evaluation.union(groups[cal]).intersection(groups[train]):
            raise ValueError("training leakage")
        prefix = "extra_" if extra else ""
        for mode, x in controls.items():
            result[prefix + mode] = joint_control(
                x, y, groups, train, cal, splits, mode
            )
        train_cues = [cues[i] for i in np.flatnonzero(train)]
        for mode in ("ridge", "pooled", "tokens", "tree", "shuffled"):
            axis = label[train].copy()
            if mode == "shuffled":
                # A shuffled axis dictionary preserves polarity and all source groups.
                axis = np.random.default_rng(seed + 47).permutation(D)[axis]
            model = Geometry.fit(
                train_cues,
                axis,
                state[train],
                groups[train],
                mode={"ridge": "pooled", "shuffled": "tree"}.get(mode, mode),
                penalty=0.0 if mode == "ridge" else 1.0,
            )
            variants = {mode: {}}
            if mode == "tree":
                maps[prefix + mode] = model
                variants.update(
                    {"no_matrix": {"rotate": False}, "exact": {"exact": True}}
                )
            for name, options in variants.items():
                a, b = model.scores(cues, **options)
                gate = calibrate(a[cal], b[cal], y[cal])
                scores = measure(y, a, state_choice(b), admitted(a, b, gate), splits)
                size = model.parameter_bytes - (
                    model.matrix.nbytes if name == "no_matrix" else 0
                )
                result[prefix + name] = {
                    "bytes": size,
                    "calibrated": gate is not None,
                    "scores": scores,
                }
                result[prefix + name]["angles"] = angles(a)
    result["stock64"]["angles"] = angles(controls["stock64"])
    result.update(
        context_trial(cues, items, partition, label, state, groups, y, splits, maps)
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    items = records() + context_rows()
    rows = [trial(args.data, s, items) for s in SEEDS]
    totals = {
        k: {
            p: {field: sum(r[k]["scores"][p][field] for r in rows) for field in panel}
            for p, panel in v["scores"].items()
        }
        for k, v in rows[0].items()
    }
    report = {
        "source": PIN,
        "seeds": list(SEEDS),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "bpe": source.ASSETS,
        "records": sha256(json.dumps(items, sort_keys=True).encode()).hexdigest(),
        "rows": rows,
        "totals": totals,
    }
    if args.check:
        if report != json.loads(Path(__file__).with_name("results.json").read_text()):
            raise SystemExit("Native geometry comparison differs")
        print("Exact geometry replay")
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
