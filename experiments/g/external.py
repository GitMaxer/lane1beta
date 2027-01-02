"""Spatial interpolation in one published table. No claim of independent labs."""
import json
import sys
import numpy as np
from hkb.connectome import Builder
from hkb.coordinates import Axis
from goa.atlas import Interpreter, State, Question, Term, LocalCache
from experiments.u13.spatial import table


def run(path):
    x, depth, _, _ = table(path, "quakes")
    _, keep = np.unique(x, axis=0, return_index=True)
    x, depth = x[keep], depth[keep]
    bins = np.minimum(15, np.floor(16*(x-x.min(0))/np.ptp(x, axis=0)).astype(int))
    split = np.random.default_rng(13992).permutation(256)[16*bins[:, 0]+bins[:, 1]] % 5
    axes = [Axis("raw", "1", "line", "rad", 2),
            Axis("signed", "1", "line", "rad", 2),
            Axis("sphere", "1", "sphere", "1", 3)]
    builder = Builder()
    ids = []
    for i, (lat, lon) in enumerate(x):
        key = builder.register("quakes", str(keep[i]), "event")
        ids.append(key)
        coords = ((lat, lon), (lat, (lon+np.pi) % (2*np.pi)-np.pi),
                  (np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))
        for axis, value in zip(axes, coords):
            axis.attach(builder, key, value, sources=("quakes",))
    graph = builder.freeze()
    known = {ids[i]: depth[i] for i in np.flatnonzero(split != 4)}
    hidden = np.flatnonzero(split == 4)
    engine = Interpreter(LocalCache(4096))
    result = {}
    for axis in axes:
        q = Question("depth", "spatial", (Term(axis),))
        medians = []
        for i in hidden:
            proposal = engine.rank(graph, q, State(1), ids[i], tuple(known))
            medians.append(np.median([known[row.target] for row in proposal.ranked[:5]]))
        err = np.abs(medians-depth[hidden])
        result[axis.name] = dict(mae=float(err.mean()), median=float(np.median(err)),
                                 over100=int(np.sum(err > 100)))
    return dict(unique=len(ids), training=len(known), held=len(hidden), scores=result)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2))
