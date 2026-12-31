"""Intervene on cortical events after decomposition, before the learned map."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .geometry import STATES, D, rank
from .sensory import Stimulus
from .transfer import fit_transfer


def evidence(cues, labels, name):
    seen = defaultdict(set)
    for cue, y in zip(cues, labels, strict=True):
        for v in getattr(cue, name):
            seen[v.tobytes()].add(int(y))
    return {k for k, s in seen.items() if len(s) <= 8}


def dropout(events, targets, rng):
    keys = sorted({t.tobytes() for t in events})
    n = sum(k in targets for k in keys)
    random = {keys[i] for i in rng.permutation(len(keys))[:n]}

    def mask(drop):
        return (
            events[[v.tobytes() not in drop for v in events]] if len(events) else events
        )

    return mask(targets), mask(random), n, len(keys)


def evaluate(x, y, overlap):
    idx, _, gap = rank(x)
    first = (idx[:, 0] == y) & (gap > 1e-7)
    second = (x >= x[np.arange(len(y)), y, None] - 1e-7).sum(1) <= 2
    return {
        "n": len(x),
        "top1": int(first.sum()),
        "top2": int(second.sum()),
        "unshared": int((~overlap).sum()),
        "unshared_top1": int((first & ~overlap).sum()),
        "unshared_top2": int((second & ~overlap).sum()),
    }


def sample(q, tokens, parts):
    # A missing full-token stream needs one zero row. Its cosine support is zero.
    return Stimulus(q.pooled, tokens if len(tokens) else np.zeros((1, D)), parts)


def run(seed, items, arrays):
    from .collect import receipt
    from .experiment import batch
    from .rotation import folds, shared_root

    rng = np.random.default_rng(57617)
    if arrays["receipt"].item() != receipt(items) or arrays["seed"].item() != seed:
        raise ValueError("foreign input observations")
    cues = batch(arrays)
    label = np.array([r.get("axis", -1) for r in items])
    state = np.array([r["state"] for r in items])
    groups = np.array([r["group"] for r in items])

    def take(m):
        return [cues[i] for i in np.flatnonzero(m)]

    results = []
    for f, extra, cal, t in folds(items):
        m = f | extra
        train = take(m)
        if set(groups[m]) & set(groups[t | cal]):
            raise ValueError("source leakage")
        models = fit_transfer(train, label[m], state[m], groups[m])
        overlap = shared_root(train, label[m] * STATES, take(t), label[t] * STATES)
        root = evidence(train, label[m], "tokens")
        part = evidence(train, label[m], "parts")
        controls = defaultdict(list)
        counts = np.zeros(4, dtype=int)
        for q in take(t):
            r, random_r, n, total = dropout(q.tokens, root, rng)
            p, random_p, k, p_total = dropout(q.parts, part, rng)
            counts += [n, total, k, p_total]

            controls["complete"].append(q)
            controls["without_roots"].append(sample(q, r, q.parts))
            controls["random_roots"].append(sample(q, random_r, q.parts))
            controls["without_parts"].append(sample(q, q.tokens, p))
            controls["random_parts"].append(sample(q, q.tokens, random_p))
            controls["without_both"].append(sample(q, r, p))
            controls["random_both"].append(sample(q, random_r, random_p))
        row = {}
        for k, v in controls.items():
            raw = models["standard"].field.integrate(v)[:, :D]
            for mode, model in models.items():
                row[mode + "_" + k] = evaluate(raw @ model.matrix, label[t], overlap)
        row["events"] = dict(
            zip(
                ["removed_tokens", "tokens", "removed_parts", "parts"], map(int, counts)
            )
        )
        results.append(row)
    return results


def main():
    from .collect import SEEDS
    from .corpus import PIN, context_rows, records

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    items = records() + context_rows()
    rows = []
    for seed in SEEDS:
        with np.load(args.data / f"{seed}.npz", allow_pickle=False) as arrays:
            rows.extend(run(seed, items, arrays))
    out = {
        k: {sub: sum(r[k][sub] for r in rows) for sub in v} for k, v in rows[0].items()
    }
    reference = json.loads(Path(__file__).with_name("rotation.json").read_text())[
        "totals"
    ]["extra_angular"]
    if any(v != reference[k] for k, v in out["standard_complete"].items()):
        raise AssertionError("baseline changed")
    result = {"source": PIN, "seeds": list(SEEDS), "rows": rows, "totals": out}
    if args.check:
        if result != json.loads(
            Path(__file__).with_name("sensitivity.json").read_text()
        ):
            raise SystemExit("Sensitivity replay differs")
        print("Exact sensitivity replay")
    else:
        print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
