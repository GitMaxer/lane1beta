"""HKB-03. Learn a sparse transport from unordered pairs of neighbourhoods.

A coordinate is a directed link to a landmark. No entity id, token, or HMCE
value enters the estimator. Rows act on the right, so path order matters.
"""
from __future__ import annotations

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .contract import name, require

MAX_WORK = 1 << 20
MIN_EXAMPLES = 6
MIN_FIT_SUPPORT = 2
MAX_MEAN_TV = .10
MAX_WORST_TV = .20
MAX_RELATIVE_TV = .25
MAX_ITERATIONS = 48
PRUNE = 1e-6


@dataclass(frozen=True)
class Pair:
    source: tuple[int, ...]
    target: tuple[int, ...]
    groups: tuple[str, ...]


def _examples(samples, size):
    """Deduplicate structural examples. Each independent group has unit mass."""
    unique = defaultdict(set)
    for row in samples:
        for indices in (row.source, row.target):
            require(type(indices) is tuple and 0 < len(indices) <= 64
                    and all(type(i) is int and 0 <= i < size for i in indices)
                    and len(set(indices)) == len(indices), "invalid neighbourhood")
        require(type(row.groups) is tuple and len(set(row.groups)) >= 2,
                "corroborating groups required")
        key = tuple(sorted(row.source)), tuple(sorted(row.target))
        unique[key].update(name(g) for g in row.groups)
    count = Counter(g for groups in unique.values() for g in groups)
    pairs = sorted(unique)
    weight = np.array([sum(1 / count[g] for g in sorted(unique[k])) for k in pairs])
    if len(pairs):
        weight /= weight.sum()
    return pairs, weight, frozenset(count)


def _support(size, pairs):
    # Repeating the same input with different outcomes cannot buy coverage.
    inputs = {x for x, _ in pairs}
    return np.bincount([i for x in inputs for i in x], minlength=size)


def _reliability(size, pairs, weights):
    """Estimate overlap from other examples only, after structural deduplication."""
    require(sum(len(x)*len(y) for x, y in pairs) <= MAX_WORK, "relation work budget exceeded")
    joint = np.zeros((size, size))
    for (x, y), w in zip(pairs, weights, strict=True):
        joint[np.ix_(x, y)] += w / (len(x)*len(y))
    marginal = joint.sum(axis=1)
    scores = np.ones(len(pairs))
    for k, ((x, y), w) in enumerate(zip(pairs, weights, strict=True)):
        own = w / len(x)
        other = marginal[list(x)] - own
        if np.all(other > 1e-14):
            mass = joint[np.ix_(x, y)].sum(axis=1) - own
            # For a clean bijection, each of |x| sources contributes >=1/|y|.
            score = np.clip(np.sum(mass / other), 0., 1.)
            scores[k] = max(.05, score**2)
    return scores


def _estimate(size, pairs, weights, rounds):
    """EM for y_j ~ sum_i x_i T_ij. Only enumerate observed co-occurrences."""
    cost = sum(len(x) * len(y) for x, y in pairs)
    require(cost <= MAX_WORK, "relation work budget exceeded")
    cells = np.empty(cost, dtype=np.int32)
    buckets = np.empty(cost, dtype=np.int32)
    mass = np.empty(cost)
    cursor = group = 0
    for (x, y), w in zip(pairs, weights, strict=True):
        # One bucket per (example, target coordinate). The equal source
        # weights within a neighbourhood cancel in the responsibility ratio.
        source = np.asarray(x, dtype=np.int32) * size
        for j in y:
            stop = cursor + len(x)
            cells[cursor:stop] = source + j
            buckets[cursor:stop] = group
            mass[cursor:stop] = w / len(y)
            cursor, group = stop, group + 1
    occupied, lookup = np.unique(cells, return_inverse=True)
    by_source = occupied // size
    values = np.ones(len(occupied))
    for iteration in range(rounds + 1):
        chosen = values[lookup]
        totals = np.bincount(buckets, weights=chosen)
        assigned = mass * chosen / totals[buckets]
        counts = np.bincount(lookup, weights=assigned)
        next_values = counts / np.bincount(by_source, weights=counts)[by_source]
        delta = np.max(np.abs(next_values - values))
        values = next_values
        if delta < 1e-8:
            break
    # Prune only once. Validation is performed on the stored model.
    keep = values >= PRUNE
    src = by_source[keep]
    normalized = values[keep] / np.bincount(src, weights=values[keep])[src]
    return src, occupied[keep] % size, normalized, iteration + 1


@dataclass(frozen=True)
class Kernel:
    """Adaptive packed transport. Unsupported rows are never extrapolated."""
    size: int
    payload: bytes

    @classmethod
    def pack(cls, size, src, dst, values, support, validation):
        # A learned point mass in every row has no probability payload.
        # Uniform support counts are scalar metadata. Never round a mixture
        # to a single destination for the sake of packing.
        if (np.array_equal(src, np.arange(size)) and np.all(values == 1.)
                and np.ptp(support) == 0 and np.ptp(validation) == 0):
            header = struct.pack("<cHH", b"M", support[0], validation[0])
            return cls(size, header + dst.astype("<u2").tobytes())
        ptr = np.r_[0, np.cumsum(np.bincount(src, minlength=size))]
        payload = b"".join(np.asarray(v, dtype=t).tobytes() for v, t in (
            (ptr, "<u4"), (support, "<u2"), (validation, "<u2"),
            (dst, "<u2"), (values, "<f4"),
        ))
        return cls(size, b"S" + payload)

    @property
    def destinations(self):
        if self.payload[:1] == b"M":
            return np.frombuffer(self.payload, "<u2", self.size, 5)
        return None

    def arrays(self):
        n = self.size
        data = memoryview(self.payload)[1:]
        if self.payload[:1] == b"M":
            fit, valid = struct.unpack_from("<HH", data)
            return (np.arange(n+1), np.full(n, fit), np.full(n, valid),
                    self.destinations, np.ones(n))
        ptr = np.frombuffer(data, "<u4", n+1)
        support = np.frombuffer(data, "<u2", n, 4*(n+1))
        validation = np.frombuffer(data, "<u2", n, 6*n+4)
        nnz = int(ptr[-1])
        dst = np.frombuffer(data, "<u2", nnz, 8*n+4)
        values = np.frombuffer(data, "<f4", nnz, 8*n+4+2*nnz)
        return ptr, support, validation, dst, values

    def covered(self):
        _, support, validation, _, _ = self.arrays()
        return (support >= MIN_FIT_SUPPORT) & (validation > 0)

    def dense(self):
        ptr, _, _, dst, values = self.arrays()
        matrix = np.zeros((self.size, self.size))
        matrix[np.repeat(np.arange(self.size), np.diff(ptr).astype(int)), dst] = values
        return matrix

    def apply(self, state):
        """Refuse the entire step if even one active input lacks support."""
        state = np.asarray(state, dtype=float)
        require(state.shape == (self.size,) and np.all(np.isfinite(state))
                and np.all(state >= 0) and abs(state.sum() - 1.) <= 1e-8,
                "normalized state required")
        direct = self.destinations
        if direct is not None:
            fit, valid = struct.unpack_from("<HH", self.payload, 1)
            if fit < MIN_FIT_SUPPORT or not valid:
                return None
            return np.bincount(direct, weights=state, minlength=self.size)
        ptr, support, validation, dst, values = self.arrays()
        active = np.flatnonzero(state)
        if (not len(active) or np.any(support[active] < MIN_FIT_SUPPORT)
                or np.any(validation[active] == 0)):
            return None
        out = np.zeros(self.size)
        for i in active:
            sl = slice(ptr[i], ptr[i+1])
            out[dst[sl]] += state[i] * values[sl].astype(float)
        return out / out.sum()


@dataclass(frozen=True)
class Fit:
    status: str
    kernel: Kernel | None
    train: int
    validation: int
    iterations: int = 0
    mean_tv: float | None = None
    worst_tv: float | None = None
    constant_tv: float | None = None
    downweighted: int = 0


def distribution(size, indices):
    x = np.zeros(size)
    x[list(indices)] = 1. / len(indices)
    return x


def learn(size, fit, validate, *, rounds=MAX_ITERATIONS, robust=False):
    """Fit one directed relation. Zero refinement rounds give co-occurrence."""
    require(type(size) is int and 1 <= size <= 512, "relation basis size")
    require(type(robust) is bool, "robust flag")
    require(type(rounds) is int and 0 <= rounds <= MAX_ITERATIONS, "iteration bound")
    require(len(fit) + len(validate) <= 4096, "example budget")
    train, weights, a = _examples(fit, size)
    check, held_weights, b = _examples(validate, size)
    n, m = len(train), len(check)
    if a & b or set(train).intersection(check):
        return Fit("partition_overlap", None, n, m)
    if min(n, m) < MIN_EXAMPLES:
        return Fit("insufficient_examples", None, n, m)
    scaling = _reliability(size, train, weights) if robust else np.ones(n)
    discounted = int(np.sum(scaling < 1. - 1e-10))
    # Neither coverage nor the held-out constant baseline gets reweighted.
    src, dst, values, iterations = _estimate(size, train, weights * scaling, rounds)
    model = Kernel.pack(size, src, dst, values, _support(size, train), _support(size, check))
    prior = np.zeros(size)
    for (_, right), w in zip(train, weights, strict=True):
        prior[list(right)] += w / len(right)
    errors, constants = [], []
    for left, right in check:
        output = model.apply(distribution(size, left))
        if output is None:
            return Fit("unsupported_validation", None, n, m, iterations, downweighted=discounted)
        goal = distribution(size, right)
        errors.append(.5 * np.abs(goal - output).sum())
        constants.append(.5 * np.abs(goal - prior).sum())
    avg = float(held_weights @ errors)
    worst = float(max(errors))
    constant = float(held_weights @ constants)
    ok = (constant > 1e-8 and avg <= min(MAX_MEAN_TV, MAX_RELATIVE_TV * constant)
          and worst <= MAX_WORST_TV)
    return Fit("admitted" if ok else "validation_error", model if ok else None, n, m,
               iterations, avg, worst, constant, discounted)
