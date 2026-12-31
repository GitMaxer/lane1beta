"""HKB-07 exploratory Blue03J replay. Run with native_trajectory on PYTHONPATH."""
from pathlib import Path
import json

import numpy as np

from .contract import require
from .mesh_dynamics import train, relative
from .mesh_memory import direct


def fold(episodes, group, cut):
    a = np.stack([e.state for e in episodes if e.template == 0 and e.group != group])
    h = np.stack([e.state for e in episodes if e.template == 2 and e.group == group])
    require(len(a) == len(h) == 8 and
            not any(np.array_equal(hi, ai) for hi in h for ai in a), "disjoint trajectories")
    fit, prefix = a[:, cut-2:], h[:, cut-2:cut]
    target = h[:, cut:]
    models = {
        "persistence": np.repeat(prefix[:, -1:], len(target[0]), axis=1),
        "mean": np.broadcast_to(a[:, cut:].mean(0), target.shape),
        "flat": direct(fit, prefix),
    }
    # Template 1 duplicates training trajectories, so don't select a
    # hyperparameter on it. Evaluate a fixed recurrent model and controls.
    for key, bounded, isotropic in (("bounded", True, True), ("no_cap", False, True),
                                    ("ridge", False, False), ("ridge_cap", True, False)):
        models[key] = train(fit, 0., bounded=bounded, isotropic=isotropic).predict(prefix)
    return dict(cut=cut, fit=len(a), held=len(h), scores={
        k: dict(roll=relative(pred, target), last=relative(pred[:, -1], target[:, -1]))
        for k, pred in models.items()})


def run():
    from blue_archive import PINS, load
    root = Path(__file__).resolve().parents[1]/"blue_path_native"
    out = {}
    for mode in PINS:
        episodes, pins = load(root, mode)
        train_rows, held = [[e.state for e in episodes if e.template == i] for i in (0, 2)]
        copies = sum(any(np.array_equal(v, w) for w in train_rows) for v in held)
        out[mode] = dict(pins=pins, naive_template_repeats=copies,
                         folds=[[fold(episodes, group, cut) for cut in (2, 3)]
                                for group in sorted({e.group for e in episodes})])
    return out


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
