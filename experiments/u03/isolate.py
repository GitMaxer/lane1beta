"""Exploratory paired projection ablation and conditional family bootstrap."""
import csv
from collections import defaultdict
import json
import numpy as np
from hkb import LocalAtlas
from ..u02.prepare import DATA
from ..u02.worlds import external
from .scales import TASKS


def measure(role, fold, family, clusters):
    d = external(role, fold)
    classes = d.view.classes
    atlas = LocalAtlas(d.world, d.view.extract(d.world, d.train, training=True), classes[2:])
    test = d.view.extract(d.world, d.test)
    full, simple = (atlas.read(test, projection=k) for k in (True, False))
    assert full.model != simple.model
    np.testing.assert_array_equal(full.wide, simple.wide)
    y = np.array([classes.index(s) for s in d.test_labels])
    a, b = full.mixed.argmax(1), simple.mixed.argmax(1)
    old = atlas.base.scores(test).argmax(1)
    for i, q in enumerate(d.test):
        clusters[family[q.subject]] += (1, int(old[i] == y[i]), int(b[i] == y[i]), int(a[i] == y[i]))
    return [len(a), int((a == y).sum()), int((b == y).sum()),
            int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())]


def resample(tasks, family):
    clusters = defaultdict(lambda: np.zeros(4, dtype=int))
    roles = {r: np.sum([measure(r, f, family, clusters) for f in range(5)], axis=0).tolist()
             for r in tasks}
    x = np.stack([clusters[k] for k in sorted(clusters)])
    rng = np.random.default_rng(20270101)
    draws = np.vstack([x[rng.integers(len(x), size=(100, len(x)))].sum(1) for _ in range(50)])
    stats = {}
    for j, k in ((1, "versus_base"), (2, "versus_cosine")):
        diff = 100*(draws[:, 3] - draws[:, j])/draws[:, 0]
        stats[k] = {"pp": float(100*(x[:, 3]-x[:, j]).sum()/x[:, 0].sum()),
                    "percentiles": np.quantile(diff, [.025, .975]).tolist()}
    return dict(roles=roles, families=len(x), totals=x.sum(0).tolist(), bootstrap=stats)


def run():
    with DATA.open(encoding="utf-8") as f:
        family = {r["language"]: r["family"] for r in csv.DictReader(f)}
    return dict(primary=resample(TASKS[:3], family), extra=resample(TASKS[3:], family))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
