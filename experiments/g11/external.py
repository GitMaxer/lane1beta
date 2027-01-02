"""Spatially held out quakes positions, no use of magnitude or depth."""
import json
import sys
import numpy as np
from hkb.coordinates import Axis
from goa.transport import Anchors
from goa.synthesis import rows, synthesize, Samples, Task
from hkb.witness import Source
from experiments.u13.spatial import table
from .transfer import compare


def panels(path):
    x, _, _, _ = table(path, "quakes")
    _, keep = np.unique(x, axis=0, return_index=True)
    x = x[keep]
    bins = np.minimum(15, np.floor(16*(x-x.min(0))/np.ptp(x, axis=0)).astype(int))
    split = np.random.default_rng(13992).permutation(256)[16*bins[:, 0]+bins[:, 1]] % 5
    lat, lon = x.T
    vectors = np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))
    for k in range(1, 5):
        ix = np.flatnonzero(split <= k if k == 1 else split == k)
        # One table. The groups name disjoint tiles, not independent instruments.
        yield Anchors(tuple(str(keep[i]) for i in ix), rows(x[ix]), rows(vectors[ix]),
                      (f"tiles{k}",))


def run(path):
    left = Axis("lat_lon", "u13", "line", "rad", 2)
    right = Axis("xyz", "u13", "line", "1", 3)
    result = compare(left, right, panels(path), tolerance=.001)
    group = list(panels(path))
    metrics = {}
    for reverse in (False, True):
        start, end = (right, left) if reverse else (left, right)
        task = Task("spatial", "quakes", (start,), end)
        def block(a):
            p, q = (a.y, a.x) if reverse else (a.x, a.y)
            return Samples(task, Source(a.groups[0]), a.ids, p, q)
        for policy in ("linear", "auto"):
            draft = synthesize(block(group[0]), block(group[1]), policy=policy)
            test = block(group[3])
            _, estimated, mask, _ = draft.frame.evaluate(test.x)
            error = np.linalg.norm(estimated-test.y, axis=1)
            metrics[start.name+"/"+policy] = dict(diagnostic_rms=float(np.mean(error**2)**.5),
                                                 supported=int(mask.sum()), rank=draft.frame.rank)
    return dict(panels=[len(p.ids) for p in group], angular_limit=.001,
                status=result, diagnostic=metrics)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), allow_nan=False, indent=2))
