"""Separate experiments after the affine gate and hidden calibration failures."""
from dataclasses import replace
import json
import sys
import numpy as np
from hkb.witness import Source, Unresolved
from goa.synthesis import synthesize, rows
from goa.transition import Transition, request
from goa.transport import Anchors
from .worlds import World
from .transfer import frames, axes, compare, measure, LIMIT
from .external import panels
from hkb.coordinates import Axis


def boundaries(seed, variant):
    world = World(seed, "independent" if variant == "stable" else "switch")
    rotation = np.linalg.qr(np.random.default_rng(seed).normal(size=(4, 4)))[0]
    def panel(i):
        s = world.panel(i)
        if variant != "rotated":
            return s
        return replace(s, x=np.asarray(s.x)@rotation)
    a, b, c = map(panel, range(3))
    x = world.inputs(3)
    results = {}
    for method in ("auto", "refined"):
        model = synthesize(a, b, policy=method)
        try:
            model.audit(c)
            accepted = True
        except Unresolved:
            accepted = False
        frame = model.frame
        _, predicted, valid, _ = frame.evaluate(x@rotation if variant == "rotated" else x)
        test = panel(3)
        model.origin.separate(test.origin)
        err = float(np.sqrt(np.mean((predicted-test.y)**2))/frame.spread)
        results[method] = dict(accepted=accepted, split=frame.cut is not None, relative=err,
            oblique=bool(frame.cut and frame.cut.direction), good=accepted and err <= .12,
            coverage=float(valid.mean()))
    return dict(seed=seed, variant=variant, **results)


def cubic(seed):
    for anchor in frames(seed, "affine"):
        x = np.asarray(anchor.x)
        y = x.copy()
        y[:, 1] += .72*x[:, 0]**3
        yield replace(anchor, y=rows(y))


def drift():
    result = {}
    for seed in range(35000, 35016):
        stream = frames(seed, "shear")
        link = Transition.learn(*axes(), next(stream), next(stream), next(stream))
        # Reserve a separate set of current anchors before any test observations.
        # Generate the same physical receiver with a different RNG stream of inputs.
        rng = np.random.default_rng(seed)
        q = np.linalg.qr(rng.normal(size=(2, 2)))[0]
        offset = rng.uniform(-.2, .2, 2)
        strength = float(rng.uniform(.36, .74))
        menu = np.random.default_rng([seed, 5]).uniform(-.9, .9, (32, 2))
        def receive(point):
            z = point.copy()
            z[1] += strength*point[0]**2
            y = z@q+offset
            if regime == "before" or (regime == "edge" and point[0] > .55):
                y[1] += .28
            return y

        ids = tuple(f"current{i}" for i in range(len(menu)))
        cases = {}
        for regime in ("stable", "before", "edge", "after"):
            for budget in ("none", "random", "cover"):
                name = regime+"/"+budget
                row = result.setdefault(name, dict(queries=0, accepted=0, unsafe=0, issued=0, right=0))
                if budget == "none":
                    cases[name] = link
                    continue
                panel = request(link, ids, menu, Source("live"), seed=seed if budget == "random" else None)
                row["queries"] += len(panel.indices)
                try:
                    cases[name] = panel.confirm([receive(menu[i]) for i in panel.indices])
                except Unresolved:
                    pass
        test = next(stream)
        x, y, final = test.matrices()
        for name, permit in cases.items():
            origin = link.forward.origin if permit is link else permit.origin
            origin.separate(final)
            regime = name.split("/")[0]
            changed = y.copy()
            if regime in ("before", "after"):
                changed[:, 1] += .28
            if regime == "edge":
                changed[x[:, 0] > .55, 1] += .28
            scores = measure(permit, link.versions, x, changed)
            row = result[name]
            row["accepted"] += 1
            row["unsafe"] += int(scores["rms"] is None or scores["rms"] > LIMIT)
            row["issued"] += scores["issued"]
            row["right"] += scores["right"]
    return result


def spatial(path):
    left = Axis("lat_lon", "u13", "line", "rad", 2)
    right = Axis("xyz", "u13", "line", "1", 3)
    return compare(left, right, panels(path), tolerance=.001, policy="precise")


def run():
    data = [boundaries(seed, kind) for kind in ("switch", "rotated", "stable")
            for seed in range(33000, 33012)]
    summary = {}
    for variant in ("switch", "rotated", "stable"):
        for policy in ("auto", "refined"):
            group = [r[policy] for r in data if r["variant"] == variant]
            summary[variant+"/"+policy] = {k: sum(int(row[k]) for row in group)
                                           for k in ("split", "oblique", "accepted", "good")}
    cubics = {}
    for policy in ("auto", "precise"):
        results = [compare(*axes(), cubic(seed), policy=policy)["G11"] for seed in range(34000, 34012)]
        cubics[policy] = dict(allowed=sum(r["accepted"] for r in results),
            right=sum(r.get("right", 0) for r in results),
            issued=sum(r.get("issued", 0) for r in results))
    return dict(summary=summary, known=boundaries(31000, "switch"), cubic=cubics,
                drift=drift(), rows=data)


if __name__ == "__main__":
    print(json.dumps(spatial(sys.argv[1]) if len(sys.argv) > 1 else run(),
                     allow_nan=False, separators=(",", ":")))
