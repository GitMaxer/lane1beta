"""Exploratory second pass specified separately after the primary results."""
import json
import numpy as np
from hkb.core import digest
from hkb.bridges import Audit, Extension
from hkb.multiscale import LocalAtlas, PairGuard, UncertainSearch, uncertain_priority
from ..u02.worlds import external
from .growth import treebanks, synthetic, SEEDS
from .scales import TASKS


def calibrated(role, fold):
    d = external(role, fold)
    classes = d.view.classes
    training = d.view.extract(d.world, d.train, training=True)
    atlas = LocalAtlas(d.world, training, classes[2:])
    calibration = atlas.read(d.view.extract(d.world, d.cal))
    guard = PairGuard.fit(calibration, d.cal_labels)
    test = atlas.read(d.view.extract(d.world, d.test))
    pair = guard.apply(test)
    budget = len(pair)//10
    score = uncertain_priority(test, test.mixed[:, 2:].sum(1))
    static = np.argsort(-score.round(12), kind="stable")[:budget]
    active = UncertainSearch(test, budget)
    while (q := active.ask()) is not None:
        active.observe(d.world, q, d.test_labels[q.index])
    chosen = [q.index for q, _ in active.history]
    hits = np.asarray([label in p for label, p in zip(d.test_labels, pair)])
    rare = np.asarray([label in classes[2:] for label in d.test_labels])
    return dict(threshold=guard.threshold, calibration=[guard.common, guard.losses],
                pair=[int(hits[~rare].sum()), int(hits[rare].sum())],
                queries=[int(rare[static].sum()), int(rare[chosen].sum())],
                distinct=[len({d.test_labels[i] for i in pick if rare[i]}) for pick in (static, chosen)],
                trace=digest([pair, static.tolist(), chosen]))


def audit(study):
    model = Extension(study.world, study.train, study.core)
    outcomes = {}
    for domain, (local, test) in study.destinations.items():
        gate = model.validate(study.world, study.witness, local)
        if not gate.passed:
            outcomes[domain] = {"gate": False}
            continue
        z = study.truth[domain]
        old = model.ablation(test, gate, "base")
        new = model.predict(test, gate)
        rows = []
        for seed in range(100):
            probe = Audit(model, test, gate, seed)
            for i in probe.indices:
                q = probe.ask()
                probe.observe(study.world, q, q.candidates[z[i]])
            result, keep, pred = probe.finish()
            rows.append([result.fixed, int(result.passed), int((old[keep] == z[keep]).sum()),
                         int((new[keep] == z[keep]).sum()), int((pred == z[keep]).sum())])
        outcomes[domain] = dict(gate=True, n=len(z), asked=len(probe.indices),
                                continued=sum(r[1] for r in rows),
                                mean_correct=np.mean(rows, axis=0).tolist()[2:],
                                trace=digest(rows))
    return outcomes


def run():
    folds = {role: [calibrated(role, i) for i in range(5)] for role in TASKS}

    def aggregate(roles):
        return {k: np.sum([row[k] for r in roles for row in folds[r]], axis=0).tolist()
                for k in ("calibration", "pair", "queries", "distinct")}

    return dict(folds=folds, primary=aggregate(TASKS[:3]), extra=aggregate(TASKS[3:]),
                ud=audit(treebanks()), synthetic={
                    str(s): {k: audit(synthetic(s, k))["C"] for k in ("compatible", "permuted")}
                    for s in SEEDS})


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
