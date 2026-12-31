"""HKB-03 preregistered corruption test. This probes the estimator, not Atlas."""
import json

import numpy as np

from .relation_example import population
from .relation_flow import distributed
from .relation_learning import Pair, learn

SEEDS = (9109, 9119, 9127, 9133, 9137)


def panel(seed, width):
    rng = np.random.default_rng(seed + width)
    perm = rng.permutation(width)
    rows = population(rng, width, 4, 8)
    clean, valid = [], []
    for i, x in enumerate(rows):
        phase = "train" if i < 6*width//4 else "validate"
        pair = Pair(tuple(map(int, x)), tuple(map(int, perm[x])), (phase+"a", phase+"b"))
        (clean if phase == "train" else valid).append(pair)
    held = np.random.default_rng(seed + 50000 + width)
    cases = np.array([held.choice(width, size=4, replace=False) for _ in range(64)])
    assert not {tuple(sorted(x)) for x in cases} & {tuple(sorted(x)) for x in rows}
    initial = np.zeros((len(cases), width))
    initial[np.arange(len(cases))[:, None], cases] = .25
    truth = cases.copy()
    for _ in range(4):
        truth = perm[truth]
    raw = []
    for rate in (0., .05, .15, .30, 1.):
        labels = np.arange(len(clean))
        selected = rng.choice(len(clean), size=round(rate*len(clean)), replace=False)
        labels[selected] = np.roll(selected, 1)
        data = [Pair(r.source, clean[j].target, r.groups) for j, r in zip(labels, clean)]
        for robust in (False, True):
            fit = learn(width, data, valid, robust=robust)
            item = dict(rate=rate, robust=robust, status=fit.status, train=fit.train,
                        discounted=fit.downweighted, mean=fit.mean_tv, worst=fit.worst_tv)
            if fit.kernel is not None:
                matrix = fit.kernel.dense()
                item["correct"] = int(np.sum(matrix[np.arange(width), perm] >
                                             np.partition(matrix, -2, axis=1)[:, -2] + 1e-5))
                state = initial
                for _ in range(4):
                    state = state @ matrix
                hits = np.take_along_axis(state, truth, axis=1)
                other = state.copy()
                np.put_along_axis(other, truth, 0., axis=1)
                item["four_steps"] = int(np.sum(hits.min(axis=1) > other.max(axis=1) + 1e-5))
                item["mass_outside"] = float(other.sum(axis=1).mean())
            raw.append(item)
    split = {}
    for robust in (False, True):
        sample = distributed(seed, width, robust=robust)
        split[str(robust)] = {k: v["equal_at_1e_5"] for k, v in sample["ordered"].items()}
    return dict(seed=seed, width=width, noise=raw, split=split)


if __name__ == "__main__":
    print(json.dumps([panel(s, n) for s in SEEDS for n in (256, 512)], allow_nan=False, indent=2))
