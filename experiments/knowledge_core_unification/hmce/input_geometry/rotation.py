"""Five-fold group-disjoint transfer. Rotate observations, never labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .collect import SEEDS, receipt
from .corpus import PIN, concepts, context_rows, records, source
from .experiment import batch, counts, state_choice
from .geometry import STATES, D, DualGate, Geometry, rank, unit


def folds(items):
    order = np.stack([np.arange(5) for _ in range(D)])
    rng = np.random.default_rng(3479)
    for r in order:
        rng.shuffle(r)
    by_group = {}
    for i, row in enumerate(order):
        for j, k in enumerate(row):
            by_group[f"{i}-{j}" if j < 4 else f"new-{i}-0"] = int(k)
    group = np.array([r["group"] for r in items])
    split = np.array([r["split"] for r in items])
    indices = np.array([by_group.get(g, -1) for g in group])
    source_rows = np.isin(split, ["fit", "cal", "held", "new"]) & (indices >= 0)
    for k in range(5):
        test = source_rows & (indices == k)
        cal = (source_rows & (indices == (k + 1) % 5)) | (
            (split == "cal") & (indices < 0)
        )
        fit = source_rows & ~(test | cal)
        yield fit, split == "extra", cal, test


def shared_root(train, labels, held, truth):
    # Used only to annotate predictions. Discard ubiquitous frame words.
    bank = {}
    for c, y in zip(train, labels, strict=True):
        for event in c.tokens:
            bank.setdefault(event.tobytes(), set()).add(y // STATES)

    def overlap(c, y):
        for event in c.tokens:
            classes = bank.get(event.tobytes(), ())
            if len(classes) <= 8 and y // STATES in classes:
                return True
        return False

    return np.array([overlap(c, y) for c, y in zip(held, truth, strict=True)])


def assess(y, axis, state, accepted, overlap):
    order, _, gap = rank(axis)
    target = axis[np.arange(len(y)), y // STATES]
    second = (axis >= target[:, None] - 1e-7).sum(1) <= 2
    stats = counts(y, order, gap > 1e-7, state, accepted, second)
    stats.update(
        unshared=int((~overlap).sum()),
        unshared_top2=int((~overlap & second).sum()),
        unshared_top1=int(
            (~overlap & (gap > 1e-7) & (order[:, 0] == y // STATES)).sum()
        ),
    )
    return stats


def evaluate(items, cues, lex, split):
    train, extra, cal, test = split
    groups = np.array([r["group"] for r in items])
    y = np.array(
        [
            r["axis"] * STATES + r["state"] if r.get("axis", -1) >= 0 else -1
            for r in items
        ]
    )
    if (
        set(groups[train | extra]) & set(groups[cal | test])
        or set(groups[cal]) & set(groups[test])
        or not np.array_equal(np.sort(y[test]), np.arange(D * STATES))
    ):
        raise AssertionError("invalid source rotation")

    def get(mask):
        return [cues[i] for i in np.flatnonzero(mask)]

    held = get(test)
    known = shared_root(get(train | extra), y[train | extra], held, y[test])
    data = {}
    predictions = {}
    for plus in (False, True):
        fit = train | extra if plus else train
        name = "extra_" if plus else ""
        for kind in ("stock64", "lexical"):
            x = (
                lex
                if kind == "lexical"
                else unit(np.stack([c.pooled for c in cues]).astype(float))
            )
            args = x[fit], y[fit], groups[fit], x[cal], y[cal]
            head = (
                concepts.fit(*args, "lexical1536")
                if kind == "lexical"
                else source.fit(*args)
            )
            joint = head.score(x[test])
            order, peak, gap = rank(joint)
            ok = np.zeros(len(held), bool)
            if head.threshold is not None:
                ok = (peak >= head.threshold[0]) & (gap >= head.threshold[1])
            predictions[name + kind] = joint.argmax(1) // STATES
            data[name + kind] = assess(
                y[test],
                joint.reshape(-1, D, STATES).max(2),
                order[:, 0] % STATES,
                ok,
                known,
            )
        model = Geometry.fit(
            get(fit), y[fit] // STATES, y[fit] % STATES, groups[fit], retain_length=True
        )
        a, b = model.scores(get(cal))
        x, s = model.scores(held)
        # Compare the same directions at fixed weights. Positive rescaling
        # can change gate decisions but never the class ranking.
        gate = DualGate.fit(a, b, y[cal])
        for mode, decision in gate.decisions(x, s).items():
            data[name + mode] = assess(y[test], x, state_choice(s), decision, known)
        order, _, gap = rank(x)
        predictions[name + "events"] = np.where(gap > 1e-7, order[:, 0], -1)
    g, idx, sizes = np.unique(groups[test], return_inverse=True, return_counts=True)
    if not np.all(sizes == STATES):
        raise AssertionError("each source must contribute four polarities")
    hits = {
        k: np.bincount(idx, weights=v == y[test] // STATES).astype(int)
        for k, v in predictions.items()
    }
    return data, {
        str(group): {k: int(v[i]) for k, v in hits.items()} for i, group in enumerate(g)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    items = records() + context_rows()
    all_folds = list(folds(items))
    if (np.stack([f[-1] for f in all_folds]).sum(0) > 1).any():
        raise AssertionError("repeated test group")
    rows = []
    paired = {}
    for seed in SEEDS:
        with np.load(args.data / f"{seed}.npz", allow_pickle=False) as data:
            if data["receipt"].item() != receipt(items) or data["seed"].item() != seed:
                raise ValueError("foreign input observations")
            cues = batch(data)
            lexical = data["lexical"]
        for fold in all_folds:
            data, hits = evaluate(items, cues, lexical, fold)
            rows.append(data)
            for group, group_hits in hits.items():
                target = paired.setdefault(group, {k: 0 for k in group_hits})
                for k, v in group_hits.items():
                    target[k] += v
    if len(paired) != 5 * D:
        raise AssertionError("missing held sources")
    comparisons = {}
    for prefix in ("", "extra_"):
        for control in ("stock64", "lexical"):
            delta = np.array(
                [v[prefix + "events"] - v[prefix + control] for v in paired.values()]
            )
            comparisons[prefix + control] = {
                "win": int((delta > 0).sum()),
                "tie": int((delta == 0).sum()),
                "loss": int((delta < 0).sum()),
                "net": int(delta.sum()),
            }
    totals = {
        k: {col: sum(r[k][col] for r in rows) for col in rows[0][k]} for k in rows[0]
    }
    result = {
        "seeds": list(SEEDS),
        "source": PIN,
        "shuffle": 3479,
        "paired": comparisons,
        "rows": rows,
        "totals": totals,
    }
    if args.check:
        if result != json.loads(Path(__file__).with_name("rotation.json").read_text()):
            raise SystemExit("Source rotation differs")
        print("Exact group rotation replay")
    else:
        print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
