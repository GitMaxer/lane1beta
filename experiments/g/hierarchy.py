"""Known binary tree structure, 2D coordinates. Geometry probe, not category learning."""
from itertools import product, combinations
import json
import numpy as np
from hkb.coordinates import Axis
from goa.atlas import distance


def tree_distance(a, b):
    prefix = 0
    for i, j in zip(a, b):
        if i != j:
            break
        prefix += 1
    return len(a)+len(b)-2*prefix


def run():
    nodes = [""] + ["".join(path) for depth in range(1, 8)
                    for path in product("01", repeat=depth)]
    def polar(label, ball):
        angle = (int(label or "0", 2)+.5)*2*np.pi / 2**len(label)
        radius = len(label)*np.log(2)
        if ball:
            radius = np.tanh(radius/2)
        return float(radius*np.cos(angle)), float(radius*np.sin(angle))

    pairs = list(combinations(nodes, 2))
    truth = np.array([tree_distance(*p) for p in pairs])
    train = np.array([max(map(len, p)) <= 5 for p in pairs])
    out = {}
    for kind in ("line", "ball"):
        axis = Axis(kind, "1", kind, "1", 2)
        point = {k: polar(k, kind == "ball") for k in nodes}
        d = np.array([distance(axis, point[a], point[b]) for a, b in pairs])
        factor = (d[train]@truth[train])/(d[train]@d[train])
        errors = abs(factor*d[~train]-truth[~train])
        out[kind] = dict(scale=float(factor), mae=float(errors.mean()),
                         p95=float(np.percentile(errors, 95)))
    return dict(nodes=len(nodes), known_layout=True, training=int(train.sum()),
                held=int((~train).sum()), metrics=out)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
