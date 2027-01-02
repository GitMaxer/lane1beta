"""Exploratory spatial replication. Map areas are never treated as new labs."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import numpy as np
from hkb.offspring import Archive, Evidence, discover_children, score
from hkb.refutation import Formula, Region
from hkb.validity import Sample, Chart
from hkb.witness import Source

HASH = {
    "volcano": "4f4ccd84f23d21a959b52161e9a57924862bb9ba6277ad52811f9383988dddb5",
    "quakes": "d674b6fb1a18dd004d44a987713f8d44b1ebe0a206f18a5f505e169c7f683926",
}


def table(path, name):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != HASH[name]:
        raise ValueError("unexpected external data")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf8"))))
    if name == "volcano":
        y = np.array([[float(r["V"+str(i)]) for i in range(1, 62)] for r in rows])
        x = np.indices(y.shape).reshape(2, -1).T*10.
        return x, y.ravel(), ("m", "m"), 12.
    x = np.array([[float(r["lat"]), float(r["long"])] for r in rows])
    return np.deg2rad(x), np.array([float(r["depth"]) for r in rows]), ("1", "1"), 100.


def trial(path, name):
    x, y, units, tolerance = table(path, name)
    n = len(y)
    _, keep = np.unique(x, axis=0, return_index=True)
    x, y = x[keep], y[keep]
    # Whole spatial tiles, not scattered points. A single common provenance
    # applies throughout. Fold identifiers are not independence certificates.
    bins = np.minimum(15, np.floor(16*(x-x.min(0))/np.ptp(x, axis=0)).astype(int))
    split = np.random.default_rng(13992).permutation(256)[16*bins[:, 0]+bins[:, 1]] % 5

    def fold(i):
        return Sample.read(Source(name+".area."+str(i)), x[split == i], y[split == i],
                           units, name)

    cal = fold(0)
    parent = Formula(("x",), float(np.median(cal.outputs)), 0.)
    chart = Chart.fit(parent.key, (cal,), parent.predict, tolerance)
    archive = Archive(Region("reference", parent, chart, ()), Evidence(fold(1)))
    family = discover_children(archive)
    # No call to audit or Adjudication: these are within-map diagnostics only.
    a, b = [family.evaluate(Evidence(fold(i))) for i in (2, 3)]
    passed = [i for i, pair in enumerate(zip(a, b)) if all(s.state == "passed" for s in pair)]
    test = fold(4)
    assignment, adjustment = family.route(test.inputs)
    mask = np.isin(assignment, passed)
    before = test.outputs-parent.predict(test.inputs)
    after = before-adjustment*mask
    repeat = [score(before[assignment == j], after[assignment == j], tolerance) for j in passed]
    return dict(sha256=HASH[name], removed=n-len(y), sizes=np.bincount(split).tolist(),
                collisions=len(archive.events), groups=len(family.groups), fitted=sum(
                    c is not None for c in family.models), both=len(passed),
                repeated=sum(s.state == "passed" for s in repeat), applied=int(mask.sum()),
                before=float(np.sqrt(np.mean(before**2))), after=float(np.sqrt(np.mean(after**2))))


def run(volcano, quakes):
    return {name: trial(p, name) for name, p in (("volcano", volcano), ("quakes", quakes))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("volcano")
    parser.add_argument("quakes")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, indent=2))
