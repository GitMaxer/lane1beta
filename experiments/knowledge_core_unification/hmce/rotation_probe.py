"""Fresh test of family discovery after independent changes of basis."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from .evolution import EvolvingGraph
from .evolution_probe import LAWS, _error, _f1, _sum, _world
from .operators import _loss, _pairs
from .rotations import AlignedTransfer, _align

SEEDS = (6311, 6323, 6343, 6353, 6361, 6373)
WORLDS = (*LAWS, "rotated", "rotated_unseen", "stretch")
EVIDENCE = Path(__file__).with_name("evidence") / "rotations.json"


def trial(seed, world, *, stable=False):
    f, c, r, h, _, cases = _world(seed, world)
    a = EvolvingGraph(f, c, r, invariant=stable, stable=False)
    b = EvolvingGraph(f, c, r, stable=stable)
    train = _pairs(b.book, f)
    cal = _pairs(b.book, c)
    first = a.rotation_classes if stable else a.concepts
    info = {}
    for arm, concepts in (("direct", first), ("invariant", b.rotation_classes)):
        ids = {k: j for j, family in enumerate(concepts) for k in family.members}
        codes = np.array([ids.get(b.locate(t.signals[0]).key, -1) for t in h])
        ix = np.array(cases)
        mask = np.triu(
            (ix[:, None] != ix[None, :]) & (ix[:, None] < 6) & (ix[None, :] < 6), 1
        )
        same = (codes[:, None] == codes[None, :]) & (codes[:, None] >= 0)
        gold = (ix[:, None] % 2 == ix[None, :] % 2) & (
            world in ("shared", "rotated", "rotated_unseen", "unseen")
        )
        info[arm] = {
            "families": len(concepts),
            "pairs": {
                "tp": int((mask & same & gold).sum()),
                "fp": int((mask & same & ~gold).sum()),
                "fn": int((mask & ~same & gold).sum()),
            },
        }
    losses = []
    for t, i in zip(h, cases, strict=True):
        if i != 6:
            continue
        x, y = t.signals
        key = b.locate(x).key
        rows = train.get(key)
        partial = _align(rows, rows[0].target, complete=True) if rows else ()
        p, q = a.predict(x), b.predict(x)
        losses.append(
            {
                "direct": _error(x if p.vector is None else p.vector, y),
                "invariant": _error(x if q.vector is None else q.vector, y),
                "partial": _error(partial[2][1].apply(x) if partial else x, y),
                "valid_partial": bool(partial),
                "a": p.status,
                "b": q.status,
            }
        )
        if stable:
            v = x
            if partial and cal.get(key):
                pick = min(
                    (op for _, op in partial[:2]),
                    key=lambda op: _loss(cal[key], op.apply),
                )
                v = pick.apply(x)
            losses[-1]["calibrated"] = _error(v, y)
    return {
        "seed": seed,
        **info,
        "rejected": dict(Counter(b.rejected.values())),
        "aligned": sum(isinstance(op, AlignedTransfer) for op in b.transfers.values()),
        "limited": b.donor_limit or b.limited or b.initial.limited,
        "losses": losses,
    }


def evaluate(stable=False):
    seeds = (6413, 6421, 6449, 6469, 6481, 6491) if stable else SEEDS
    arms = ("fixed", "adaptive") if stable else ("direct", "invariant")

    runs, summary = {}, {}
    for world in WORLDS:
        rows = [trial(seed, world, stable=stable) for seed in seeds]
        if stable:
            for row in rows:
                for old, new in zip(("direct", "invariant"), arms, strict=True):
                    row[new] = row.pop(old)
                    for loss in row["losses"]:
                        loss[new] = loss.pop(old)

        runs[world] = rows
        losses = [p for r in rows for p in r["losses"]]
        summary[world] = {
            arm: {
                "counts": [r[arm]["families"] for r in rows],
                "pairs": _f1(r[arm]["pairs"] for r in rows),
                "status": dict(Counter(p[key] for p in losses)),
            }
            for arm, key in zip(arms, ("a", "b"), strict=True)
        }
        summary[world].update(
            n=len(losses),
            aligned=sum(r["aligned"] for r in rows),
            unavailable=sum(not p["valid_partial"] for p in losses),
            limited=sum(r["limited"] for r in rows),
            rejected=_sum(r["rejected"] for r in rows),
            mse={
                k: round(float(np.mean([p[k] for p in losses])), 8)
                for k in (
                    (*arms, "partial", "calibrated") if stable else (*arms, "partial")
                )
            },
        )
        print(world, summary[world], flush=True)
    if stable:
        runs["stress"] = []
        counts = {arm: Counter() for arm in arms}
        for seed in range(6500, 6536):
            f, c, r, *_ = _world(seed, "unique")
            item = {"seed": seed}
            for flag, arm in enumerate(arms):
                g = EvolvingGraph(f, c, r, stable=bool(flag))
                sizes = [len(rc.members) for rc in g.rotation_classes]
                item[arm] = {"sizes": sizes, "transfers": len(g.transfers)}
                counts[arm].update(
                    books=1,
                    affected=int(bool(sizes)),
                    false_pairs=sum(n * (n - 1) // 2 for n in sizes),
                    transfers=len(g.transfers),
                )
            runs["stress"].append(item)
        summary["stress"] = {arm: dict(v) for arm, v in counts.items()}
        print(summary["stress"], flush=True)
    raw = json.dumps(
        runs, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "seeds": list(seeds),
        "sha256_json": sha256(raw).hexdigest(),
        "summary": summary,
    }, raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stable", action="store_true")
    args = parser.parse_args()
    report, raw = evaluate(args.stable)
    expected = EVIDENCE.with_name("stability.json") if args.stable else EVIDENCE
    if args.out:
        with args.out.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    if report != json.loads(expected.read_text(encoding="utf-8")):
        raise SystemExit("Rotation replay differs")
    print("Exact rotation replay", report["sha256_json"])
