"""Compare frozen alternatives on paired examples. Calibration is never reused as test."""
from itertools import combinations
import json
import numpy as np
from hkb.core import digest
from hkb.witness import Unresolved
from goa.synthesis import synthesize, rows
from goa.consequences import _fit as diagonal
from .worlds import World, KINDS

POLICIES = ("linear", "solo", "joint", "groups", "auto")


def nearest(z, supported):
    d = ((z[:, None, :]-z[None, :, :])**2).sum(axis=2)
    np.fill_diagonal(d, np.inf)
    d[:, ~supported] = np.inf
    index = np.argmin(d, axis=1)
    first, second = np.partition(d, 1, axis=1)[:, :2].T
    return np.where(supported & np.isfinite(first) & (first+1e-12 < second), index, -1)


def prepare(world):
    train, choose, audit = [world.panel(i) for i in range(3)]
    x = world.inputs(3)
    held_out = audit.origin.merge(train.origin, choose.origin)
    raw = np.asarray(train.x)
    scaled = (x-raw.mean(0))/raw.std(0)
    # Same nonnegative diagonal objective as G07, one row per unordered pair.
    i, j = np.triu_indices(len(raw), 1)
    y = np.asarray(train.y)
    weights = diagonal((raw[i]-raw[j])**2, ((y[i]-y[j])**2).mean(1))
    rankings = {"raw": scaled, "diagonal": x*np.sqrt(weights)}
    models = {}
    for policy in POLICIES:
        draft = synthesize(train, choose, policy=policy)
        z, estimate, valid, _ = draft.frame.evaluate(x)
        try:
            draft.audit(audit)
            approved = True
        except Unresolved:
            approved = False
        rankings[policy] = z
        models[policy] = draft, estimate, valid, approved
    full = {k: nearest(z, np.ones(len(x), bool)) for k, z in rankings.items()}
    safe = {k: nearest(rankings[k], valid & approved)
            for k, (_, _, valid, approved) in models.items()}
    pin = digest([dict((k, row.tolist()) for k, row in table.items()) for table in (full, safe)]
                 + [{k: rows(v[1]) for k, v in models.items()}])
    return full, safe, models, pin, held_out


def trial(seed, kind):
    w = World(seed, kind)
    full, safe, models, pin, seen = prepare(w)
    hidden = w.panel(3)
    seen.separate(hidden.origin)
    x, y = hidden.arrays(w.task)
    target = nearest(w.responses(x, novel=True), np.ones(len(x), bool))
    if min(target) < 0:
        raise AssertionError("ambiguous simulator target")
    log = dict(seed=seed, kind=kind, pin=pin, questions=len(x),
               full={k: int(sum(v == target)) for k, v in full.items()}, policies={})
    for k, (draft, prediction, valid, approved) in models.items():
        draft.origin.separate(hidden.origin)
        frame = draft.frame
        structure = [{pair for g in p.basis.groups for pair in combinations(g, 2)}
                     for p in frame.patches]
        matches = (structure == w.layout() and
                   (frame.cut is None or frame.cut.axis == w.perm[3]))
        error = float(np.sqrt(np.mean((prediction-y)**2))/frame.spread)
        offered = int(sum(safe[k] >= 0))
        log["policies"][k] = dict(layout=bool(matches), rank=frame.rank,
            rank_ok=frame.rank == w.latent(x).shape[1], cost=frame.parameters,
            models=draft.trials, families=[p.basis.kind for p in frame.patches],
            split=frame.cut is not None, relative=error, approved=approved, offered=offered,
            right=int(sum(safe[k] == target)), bad_transfer=approved and error > .12)
    return log


def aggregate(records):
    out = dict(n=sum(r["questions"] for r in records), worlds=len(records),
               full={k: sum(r["full"][k] for r in records) for k in records[0]["full"]})
    for k in POLICIES:
        part = [r["policies"][k] for r in records]
        out[k] = {field: sum(int(row[field]) for row in part) for field in
                  ("layout", "rank_ok", "split", "approved", "offered", "right", "bad_transfer")}
        for field in ("relative", "cost", "models"):
            out[k][field] = float(np.mean([row[field] for row in part]))
    return out


def run():
    logs = [trial(seed, kind) for seed in range(31000, 31012) for kind in KINDS]
    by_seed = []
    for seed in range(31000, 31012):
        group = [r["full"] for r in logs if r["seed"] == seed]
        by_seed.append(sum(r["auto"]-r["diagonal"] for r in group))
    return dict(total=aggregate(logs), paired_auto_minus_diagonal=by_seed,
                cases={k: aggregate([r for r in logs if r["kind"] == k]) for k in KINDS},
                records=logs)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
