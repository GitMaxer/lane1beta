"""Induce functional similarity from observed actions and independent interventions."""
from dataclasses import dataclass
from math import isfinite
import numpy as np
from hkb.core import digest, _names
from hkb.panels import Origin
from hkb.witness import Unresolved
from .atlas import Question, Term, distance


@dataclass(frozen=True)
class Trials:
    source: object                 # hkb.witness.Source
    actions: tuple                 # identifiers of actual interventions
    subjects: tuple
    responses: tuple               # subjects × actions, common output unit

    def read(self):
        _names(*self.actions, *self.subjects)
        a = np.asarray(self.responses, float)
        if (len(set(self.actions)) != len(self.actions) or len(self.actions) < 2 or
                len(set(self.subjects)) != len(self.subjects) or len(self.subjects) < 3 or
                a.shape != (len(self.subjects), len(self.actions)) or not np.isfinite(a).all()):
            raise ValueError("complete distinct interventions required")
        return a, Origin(frozenset(self.source.groups), frozenset(self.actions),
                         frozenset(digest([self.subjects, a[:, i].tolist()])
                                   for i in range(a.shape[1])))


def substitutions(opening, check, *, tolerance):
    """Complete linkage prevents A~B and B~C from silently merging distant A,C."""
    x, a = opening.read()
    y, b = check.read()
    a.separate(b)
    if opening.subjects != check.subjects or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("incompatible interventions")
    groups = []
    subjects = opening.subjects
    for i in sorted(range(len(x)), key=subjects.__getitem__):
        for group in groups:
            if np.max(np.abs(x[group]-x[i])) <= tolerance:
                group.append(i)
                break
        else:
            groups.append([i])
    # Never split and re-fit using answers to the independent challenge.
    return tuple((tuple(subjects[i] for i in group),
                  bool(np.max(np.ptp(y[group], axis=0)) <= tolerance))
                 for group in groups if len(group) > 1)


def _design(trials, points, axes):
    responses, origin = trials.read()
    if set(points) != set(trials.subjects):
        raise ValueError("incomplete training subjects")
    features, targets = [], []
    for i, subject in enumerate(trials.subjects):
        for j in range(i):
            p, q = points[subject], points[trials.subjects[j]]
            features.append([(distance(k, p[k], q[k])/k.scale)**2 for k in axes])
            targets.append(np.mean((responses[i]-responses[j])**2))
    return np.asarray(features), np.asarray(targets), origin


@dataclass(frozen=True)
class Learned:
    question: Question
    origin: Origin
    audit_error: float
    subjects: frozenset

    def apply(self, subjects, withdrawn=()):
        if self.origin.groups.intersection(withdrawn) or self.subjects.intersection(subjects):
            raise Unresolved("stale or in-sample transfer")
        return self.question


def induce(goal, context, axes, train, check, *, tolerance=.1):
    """Fit a nonnegative diagonal metric to pairwise consequence differences.

    train/check each contain a Trials and a mapping subject -> axis -> coordinates.
    New operators and new entities are both held out.
    """
    axes = tuple(axes)
    if not axes or len(set(axes)) != len(axes) or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid geometry candidates")
    x, y, a = _design(*train, axes)
    u, v, b = _design(*check, axes)
    origin = a.separate(b)
    subjects = set(train[0].subjects)
    if subjects.intersection(check[0].subjects):
        raise ValueError("repeated training entities")
    w = _fit(x, y)
    if not np.linalg.norm(v):
        raise Unresolved("no contrast in audit")
    err = float(np.linalg.norm(u@w-v)/np.linalg.norm(v))
    if not isfinite(err) or err > tolerance:
        raise Unresolved("consequences did not transfer")
    terms = tuple(Term(k, float(c/w.sum()), True) for k, c in zip(axes, w) if c)
    return Learned(Question(goal, context, terms), origin, err,
                   frozenset(subjects.union(check[0].subjects)))


def _fit(x, y):
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise Unresolved("indistinguishable geometries")
    # Coordinate descent on nonnegative least squares, no dependence on SciPy.
    w = np.zeros(x.shape[1])
    residual = y.copy()
    for _ in range(256):
        before = w.copy()
        for j, column in enumerate(x.T):
            residual += column*w[j]
            w[j] = max(0., column@residual/(column@column))
            residual -= column*w[j]
        if np.linalg.norm(w-before) < 1e-10:
            break
    if not np.all(np.isfinite(w)) or w.sum() <= 1e-12:
        raise Unresolved("no observable differences")
    w[w < 1e-5*w.max()] = 0.
    return w


def select(goal, context, candidates, train, check, *, tolerance=.1):
    """Select using training only, then spend the independent audit once."""
    scored = []
    for option in candidates:
        axes = tuple(option)
        x, y, _ = _design(*train, axes)
        try:
            w = _fit(x, y)
        except Unresolved:
            continue
        scored.append((float(np.linalg.norm(x@w-y)), axes))
    if not scored:
        raise Unresolved("no identifiable view")
    best = min(scored, key=lambda item: item[0])[1]
    return induce(goal, context, best, train, check, tolerance=tolerance)
