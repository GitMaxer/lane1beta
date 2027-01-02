"""Known paired entities, hidden transition, two distinct validation directions."""
from dataclasses import asdict
import json
import numpy as np
from hkb.core import digest
from hkb.coordinates import Axis
from hkb.witness import Unresolved
from goa.synthesis import rows
from goa.transport import Anchors, Bridge
from goa.transition import Transition

MODES = ("affine", "shear", "fold", "drift")
LIMIT = .04


def axes():
    return Axis("scanner", "1", "line", "1", 2), Axis("receiver", "2", "line", "1", 2)


def frames(seed, mode):
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    offset = rng.uniform(-.2, .2, 2)
    strength = float(rng.uniform(.36, .74))
    for stage, size in enumerate((144, 72, 96, 64)):
        edge = 1. if stage == 0 else .9
        x = rng.uniform(-edge, edge, (size, 2))
        u = x.copy()
        if mode in ("shear", "drift"):
            u[:, 1] += strength*x[:, 0]**2
        if mode == "fold":
            u[:, 0] = x[:, 0]**2
        y = u@q + offset + rng.normal(0., .0005, x.shape)
        if mode == "drift" and stage == 3:
            y[:, 1] += .28
        ids = tuple(f"entity{stage}.{i}" for i in range(size))
        yield Anchors(ids, rows(x), rows(y), (f"sensor{stage}",))


def measure(link, versions, x, y):
    """Freeze projected coordinates before evaluating matched anchor identity."""
    emitted = []
    for i, a in enumerate(x):
        try:
            b, loss, _ = link.transfer(a, versions=versions)
            emitted.append((i, b, loss))
        except Unresolved:
            continue
    pin = digest(emitted)
    if not emitted:
        return dict(issued=0, right=0, rms=None, residual=None, pin=pin)
    ids = np.array([i for i, _, _ in emitted])
    predicted = np.asarray([b for _, b, _ in emitted])
    distances = np.linalg.norm(predicted[:, None]-y[None, :], axis=2)
    rms = float(np.sqrt(np.mean(np.sum((predicted-y[ids])**2, axis=1))))
    return dict(issued=len(ids), right=int(np.sum(distances.argmin(1) == ids)), rms=rms,
                residual=float(max(v[2] for v in emitted)), pin=pin)


def compare(left, right, batches, tolerance=LIMIT, policy="auto"):
    versions = tuple(digest(asdict(axis)) for axis in (left, right))
    training, selection, audit = [next(batches) for _ in range(3)]
    def linear():
        # Give G09 both construction panels, the same total number of anchors.
        training.matrices()[2].separate(selection.matrices()[2])
        pooled = Anchors(training.ids+selection.ids, training.x+selection.x,
                         training.y+selection.y, training.groups+selection.groups)
        return Bridge.fit(versions, pooled, audit, tolerance=tolerance)
    def adaptive():
        return Transition.learn(left, right, training, selection, audit, tolerance=tolerance, policy=policy)
    results, links = {}, {}
    for name, constructor in (("G09", linear), ("G11", adaptive)):
        try:
            links[name] = constructor()
        except Unresolved as exc:
            results[name] = dict(accepted=False, reason=str(exc))
    test = next(batches)
    x, y, final = test.matrices()
    training.matrices()[2].separate(selection.matrices()[2]).separate(audit.matrices()[2]).separate(final)
    for name, link in links.items():
        scores = measure(link, versions, x, y)
        if name == "G11":
            reverse = measure(link, versions[::-1], y, x)
            scores.update(reverse=reverse, maps=[
                [p.basis.kind for p in chart.frame.patches] for chart in (link.forward, link.inverse)])
        results[name] = dict(accepted=True, **scores)
    return dict(n=len(x), **results)


def run():
    report, logs = {}, []
    for mode in MODES:
        items = [dict(seed=seed, mode=mode, **compare(*axes(), frames(seed, mode)))
                 for seed in range(32000, 32012)]
        logs.extend(items)
        for arm in ("G09", "G11"):
            ok = [r[arm] for r in items if r[arm]["accepted"]]
            summary = dict(panels=len(items), accepted=len(ok), queries=sum(r["n"] for r in items),
                           issued=sum(r["issued"] for r in ok), right=sum(r["right"] for r in ok),
                           failed=sum(r["rms"] is None or r["rms"] > LIMIT for r in ok))
            if arm == "G11":
                summary["back_issued"] = sum(r["reverse"]["issued"] for r in ok)
                summary["back_right"] = sum(r["reverse"]["right"] for r in ok)
            report[mode+"/"+arm] = summary
    return dict(summary=report, records=logs)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
