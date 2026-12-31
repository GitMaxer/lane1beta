"""Generate physical evidence separately from retrieval. Never train on a query."""

from dataclasses import replace
from itertools import product

import numpy as np

from ..input_geometry.geometry import unit
from .geometry import CueMap
from .language import counts
from .operators import ActionSpace, Catalogue, Lesson, Observations

GRID = tuple(product(range(8), repeat=2))
SPLITS = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 3, 5), (2, 4, 6, 7))
NOISE = (0.0, 0.15, 0.45)


def rotation(i, j):
    # Positive yaw around z followed by positive pitch in the y-z plane about x.
    a, b = np.pi * i / 4, np.pi * j / 4
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, cb, sb], [0, -sb, cb]]
    )


def world(seed, noise):
    rng = np.random.default_rng(seed + 1607)
    sensor = np.linalg.qr(rng.normal(size=(64, 3)))[0].T

    def trials(i, j, sigma):
        x = unit(rng.normal(size=(10, 3)))
        y = x @ rotation(i, j) + sigma * rng.normal(size=x.shape)
        # Match means, even under noise. Each opposite pair has only one
        # independent noise draw and counts as one underlying observation.
        return Observations(np.vstack([x, -x]) @ sensor, np.vstack([y, -y]) @ sensor)

    catalogue = Catalogue.fit([trials(i, j, 0.03) for i, j in GRID])
    lessons = [trials(i, j, noise) for i, j in GRID]
    probes = unit(rng.normal(size=(32, 3))) @ sensor
    truth = [probes @ sensor.T @ rotation(i, j) @ sensor for i, j in GRID]
    return catalogue, lessons, probes, truth


def split(offsets):
    known = np.array([(j - i) % 8 in offsets for i, j in GRID])
    return np.flatnonzero(known), np.flatnonzero(~known)


def command(s, prefix, i, j):
    return s[prefix + "_yaw"][i], s[prefix + "_pitch"][j]


def source_only(s):
    # Direct transfer with the same boundaries and an explicitly labelled source.
    space = []
    for name in ("yaw", "pitch"):
        head = CueMap.fit(s["source_" + name], np.eye(64)[:8])
        space.append(head.predict(s["test_" + name])[:, :8])
    return np.array(
        [(space[0][i, :, None] + space[1][j, None, :]).ravel() for i, j in GRID]
    )


def compare(s, seed, noise, offsets):
    bank, data, probes, truth = world(seed, noise)
    train, test = split(offsets)
    rng = np.random.default_rng(seed + 1181)
    rng.shuffle(train)
    rows = [Lesson(*command(s, "demo", *GRID[k]), data[k]) for k in train]
    graph = ActionSpace.fit(bank, rows)
    sham = ActionSpace.fit(
        bank, [replace(r, states=rows[i - 1].states) for i, r in enumerate(rows)]
    )
    summary = {
        "words": counts(source_only(s)[test], test),
        "observed": {"n": len(rows), "rejected": graph.rejected},
    }
    for mode in ("seen", "sum", "rectangle", "reverse", "sync", "shuffled"):
        scores = []
        errors = []
        model = sham if mode == "shuffled" else graph
        for k in test:
            first, second = command(s, "test", *GRID[k])
            action = model.action(
                first, second, mode="sync" if mode == "shuffled" else mode
            )
            scores.append(bank.scores(action))
            pred = bank.predict(action, probes)
            if pred is not None:
                errors.append(float(np.mean(np.sum((pred - truth[k]) ** 2, axis=1))))
        summary[mode] = {
            **counts(np.vstack(scores), test),
            "predicted": len(errors),
            "error_sum": round(sum(errors), 6),
        }
    return summary


def evaluate(signals, seed):
    rows = {}
    for noise in NOISE:
        rows[str(noise)] = [
            compare(signals, seed, noise, offsets) for offsets in SPLITS
        ]
    rows["disconnected"] = [compare(signals, seed, 0.0, (0, 2, 4, 6))]
    return rows
