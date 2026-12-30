"""Cross-facet HKB-02. Frozen readout programs, no example bank at inference.

The three barycentric weights map to one complex point in the triangle.
Multiplication gives a bilinear circular convolution of two triads. A reflected
factor changes which endpoint is bound to which. The inventory order is fixed.
"""
from __future__ import annotations

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .contract import INDEX, LABELS
from .conditional import CELL, distribution, select_cells
from .lattice import Field

_ROOTS = np.array([1, complex(-.5, np.sqrt(.75)), complex(-.5, -np.sqrt(.75))])
_NONE = 255
_CONST = 254
# target, factors, supports, fit/validation groups & events, complex slope/intercept, relative CV loss,
# optional level source, observed interval, level slope/intercept
_RULE = struct.Struct("<BBBHHHHHHfffffBBBff")
MIN_EVENTS = 6
MAX_LOSS = 0.20             # relative to the leave-occurrence-out constant
MAX_LEVEL_RMSE = 0.5        # in original level units
MAX_BINDINGS = 524288        # cap input/output incidences before materialization
MAX_CELLS = 24_000_000      # aggregate work ceiling per directional compilation
_CHUNK = 131072             # cap candidate x occurrence temporary matrices


def _signals(values):
    """id, 64+id, 128+id = triangle, reflected triangle, ordered level."""
    x = np.zeros(193, dtype=np.complex128)
    x[-1] = 1
    for i, (level, weights) in values.items():
        z = np.dot(weights, _ROOTS)
        x[i], x[64+i], x[128+i] = z, z.conjugate(), 2 * level / 63 - 1
    return x


def _screen(x, y, w, indices, pairs, baseline):
    """Prune by a necessary condition, before exact deletion diagnostics.

    PRESS >= weighted training SSE = Var(y) - |Cov(f,y)|² / Var(f).
    Compute sufficient moments of all products by three small matrix products.
    The inequality is cross-multiplied and relaxed for float64 round-off.
    """
    codes = np.array([i + d for i in indices for d in (0, 64, 128)], dtype=int)
    varies = np.max(np.abs(x - x[:1]), axis=0) > 1e-8
    a = codes[varies[codes]]
    b = np.append(a if pairs else [], -1).astype(int)
    left, right = x[:, a], x[:, b]
    mean = left.T @ (w[:, None] * right)
    variance = (np.abs(left)**2).T @ (w[:, None] * np.abs(right)**2) - np.abs(mean)**2
    centered = y - w @ y
    covariance = left.T @ ((w * centered.conj())[:, None] * right)
    need = (w @ np.abs(centered)**2 - MAX_LOSS * baseline) * variance
    useful = (b == -1) | (a[:, None] % 64 < b % 64)
    keep = useful & (np.abs(covariance)**2 + 1e-10 >= need)
    i, j = np.nonzero(keep)
    return np.column_stack((a[i], b[j]))


def _fit_lines(x, y, weights):
    """Weighted complex least squares with analytic leave-one-event-out risk."""
    mean = weights @ x
    center = weights @ y
    u = x - mean
    squares = np.abs(u)**2
    energy = weights @ squares
    denom = np.maximum(energy, 1e-12)
    slope = (weights * (y - center)) @ u.conj() / denom
    residual = (y - center)[:, None] - u * slope
    leverage = weights[:, None] * (1 + squares / denom)
    risk = weights @ (np.abs(residual) / np.maximum(1 - leverage, 1e-12))**2
    risk[(energy < 1e-10) | (leverage.max(axis=0) >= 1 - 1e-8)] = np.inf
    return slope, center - mean * slope, risk


def _level_line(features, y, weights, inputs):
    if np.ptp(y) == 0:
        return _CONST, 0, 63, 0., float(y[0])
    x = features[:, [128 + i for i in inputs]].real
    slopes, intercepts, risk = _fit_lines(x, y, weights)
    i = int(risk.argmin())
    if (risk[i] > MAX_LEVEL_RMSE**2 or
            np.count_nonzero(risk <= risk[i] + 1e-10) != 1):
        return _NONE, 0, 0, 0., 0.
    levels = np.rint((x[:, i] + 1) * 31.5)
    return inputs[i], int(levels.min()), int(levels.max()), slopes[i], intercepts[i]


def _weights(samples):
    count = Counter(g for _, _, groups in samples for g in groups)
    w = np.array([sum(1 / count[g] for g in sorted(groups)) for _, _, groups in samples])
    return len(count), w / w.sum()


def _select(samples, indices, pairs):
    """Up to two indistinguishable hypotheses. Require consensus on actual cues."""
    x = np.stack([_signals(values) for values, _, _ in samples])
    y = np.array([np.dot(target[1], _ROOTS) for _, target, _ in samples])
    levels = np.array([target[0] for _, target, _ in samples], dtype=float)
    # Repeated testimony cannot create additional validation rows. Each
    # declared group contributes unit mass across its supported occurrences.
    group_count, w = _weights(samples)
    baseline = w @ (np.abs(y - w @ y) / (1 - w))**2
    if baseline < 1e-10:
        return (), "constant"
    candidates = _screen(x, y, w, indices, pairs, baseline)
    block = max(1, _CHUNK // len(samples))
    fits = []
    for pos in range(0, len(candidates), block):
        a, b = candidates[pos:pos + block].T
        slopes, offsets, loss = _fit_lines(x[:, a] * x[:, b], y, w)
        relative = loss / baseline
        # Three are sufficient to detect an unresolved tie per block.
        for k in np.argsort(relative, kind="stable")[:3]:
            if relative[k] <= MAX_LOSS:
                fits.append((float(relative[k]), int(a[k]), int(b[k]), slopes[k], offsets[k]))
    if not fits:
        return (), "no_gain"
    best = min(r[0] for r in fits)
    routes = [r for r in fits if r[0] <= best + 1e-7]
    if len(routes) > 2:
        return (), "aliased"

    def support(code):
        if code == -1:
            return 0
        data = [v[code % 64] for v, _, _ in samples]
        if code >= 128:
            levels = [v[0] for v in data]
            return min(levels) | (max(levels) << 6)
        return sum(1 << k for k in range(3) if any(w[k] for _, w in data))

    chosen = []
    for loss, a, b, slope, bias in routes:
        ids = [a % 64] + ([] if b == -1 else [b % 64])
        line = _level_line(x, levels, w, ids)
        chosen.append((a, _NONE if b == -1 else b, support(a), support(b),
                       group_count, len(samples), 0, 0,
                       slope.real, slope.imag, bias.real, bias.imag, loss, *line))
    return chosen, None


def _agreed(rows, minimum, before):
    """Only unanimous level + microzone pairs corroborated within this event."""
    claims = defaultdict(lambda: defaultdict(set))
    for row in rows:
        micro, levels = ((row.before, row.before_levels) if before else
                         (row.after, row.after_levels))
        if levels is None:
            continue
        levels = dict(levels)
        for i, p in micro:
            claims[i][levels[i], p].add((row.source, row.group))
    result = {}
    for i, variants in claims.items():
        if len(variants) == 1:
            value, groups = next(iter(variants.items()))
            if len({g for _, g in groups}) >= minimum:
                result[i] = value, groups
    return result


def compile_chart(events, minimum, *, reverse=False, pairs=True):
    """Events are current, positive Atlas occurrences in one typed context."""
    fit, validation = defaultdict(list), defaultdict(list)
    owners = {}
    remaining = MAX_BINDINGS
    for rows in events:
        partition = rows[0].partition
        for row in rows:
            if (row.partition != partition or
                    owners.setdefault(row.group, partition) != partition):
                return SpatialChart(b"", (("partition_overlap", 1),))
        targets = fit if partition == "fit" else validation
        left = _agreed(rows, minimum, not reverse)
        right = _agreed(rows, minimum, reverse)
        remaining -= len(left) * len(right)
        if remaining < 0:
            return None
        for j, (target, groups) in right.items():
            # Never splice an input from one source to an unpaired target from
            # another. All candidate factors must share actual paired witnesses.
            values = {i: value for i, (value, g) in left.items() if groups <= g}
            targets[j].append((values, target, {g for _, g in groups}))

    packed, cells = bytearray(), bytearray()
    skipped = Counter()
    budget = MAX_CELLS
    for j, samples in sorted(fit.items()):
        if len(samples) < MIN_EVENTS:
            skipped["insufficient_events"] += 1
            continue
        indices = sorted(set.intersection(*(set(row[0]) for row in samples)))
        if not indices:
            skipped["no_common_inputs"] += 1
            continue
        k = len(indices)
        budget -= len(samples) * (3*k + (9*k*(k-1)//2 if pairs else 0))
        if budget < 0:
            return None
        routes, reason = _select(samples, indices, pairs)
        conditional = pairs and reason == "no_gain"
        if conditional:
            routes, reason = select_cells(samples, indices, *_weights(samples), MAX_LOSS)
        if reason:
            skipped[reason] += 1
            continue
        model, reason = _validate(j, routes, samples, validation[j], conditional)
        if reason:
            skipped[reason] += 1
        else:
            (cells if conditional else packed).extend(model)
    return SpatialChart(bytes(packed), tuple(sorted(skipped.items())), bytes(cells))


@dataclass(frozen=True)
class Completion:
    facet: str
    level: float | None
    weights: tuple
    candidates: tuple
    factors: tuple
    groups: int
    occurrences: int
    validation_groups: int
    validation_occurrences: int
    relative_loss: float


def _factor_label(code):
    return LABELS[code % 64], ("triangle", "reflection", "level")[code // 64]


def _apply(row, values, x):
    (j, a, b, sa, sb, groups, n, vg, vn, ar, ai, br, bi, loss,
     src, lo, hi, slope, bis) = row
    factors = (a,) if b == _NONE else (a, b)
    if any(code % 64 not in values for code in factors):
        return None, "missing_input"
    for code, support in ((a, sa), (b, sb)):
        if code == _NONE:
            continue
        level, w = values[code % 64]
        if code >= 128:
            if not (support & 63) <= level <= (support >> 6):
                return None, "outside_levels"
        elif any(v and not support & (1 << k) for k, v in enumerate(w)):
            return None, "unseen_vertex"
    z = complex(ar, ai) * x[a] * (1 if b == _NONE else x[b]) + complex(br, bi)
    p = (1 + 2 * (z * _ROOTS.conj()).real) / 3
    if p.min() < -1e-5:
        return None, "outside_triangle"
    p = np.maximum(p, 0.)
    p /= p.sum()
    level = None
    if src == _CONST:
        level = bis
    elif src != _NONE and lo <= values[src][0] <= hi:
        value = slope * x[src+128].real + bis
        if -1e-5 <= value <= 63.00001:
            level = float(np.clip(value, 0, 63))
    winners = tuple(int(i) for i in np.flatnonzero(p.max() - p <= 1e-5))
    return Completion(LABELS[j], level, tuple(map(float, p)), winners,
                      (tuple(map(_factor_label, factors)),), groups, n, vg, vn, loss), None


def _validate(j, routes, training, validation, conditional):
    """One independent test of the frozen FP32 rule(s). Never select a runner-up."""
    if len(validation) < MIN_EVENTS:
        return None, "insufficient_validation"
    _, w = _weights(training)
    mean = w @ np.array([target[1] for _, target, _ in training])
    groups, w = _weights(validation)
    model = bytearray()
    for rule in routes:
        # Attach validation support only after selection. Validate the exact
        # quantized payload served to the reader, including both alternatives.
        if conditional:
            row = (j, *rule[:4], groups, len(validation), *rule[6:])
            model.extend(CELL.pack(*row))
        else:
            row = (j, *rule[:6], groups, len(validation), *rule[8:])
            model.extend(_RULE.pack(*row))
    chart = (SpatialChart(b"", (), bytes(model)) if conditional else
             SpatialChart(bytes(model), ()))
    loss = baseline = 0.
    valid_levels = True
    for mass, (values, (level, p), _) in zip(w, validation, strict=True):
        field = Field(tuple((i, *values[i]) for i in sorted(values)))
        result, _ = chart.predict(field)
        if not result:
            return None, "validation_abstention"
        pred = result[0]
        loss += mass * np.sum(np.square(np.subtract(pred.weights, p)))
        baseline += mass * np.sum((mean - p)**2)
        if pred.level is None or abs(pred.level - level) > MAX_LEVEL_RMSE:
            valid_levels = False
    if baseline < 1e-10 or loss > MAX_LOSS * baseline:
        return None, "validation_error"
    if not conditional and not valid_levels:
        model = b"".join(_RULE.pack(*row[:-5], _NONE, 0, 0, 0., 0.)
                         for row in _RULE.iter_unpack(model))
    return model, None


@dataclass(frozen=True)
class SpatialChart:
    rules: bytes
    skipped: tuple
    cells: bytes = b""

    @property
    def payload(self):
        if not (self.rules or self.cells):
            return b""
        return struct.pack("<H", len(self.rules)) + self.rules + self.cells

    def predict(self, field: Field):
        values = {i: (level, w) for i, level, w in field.rows}
        x = _signals(values)
        routes = defaultdict(list)
        for row in _RULE.iter_unpack(self.rules):
            routes[row[0]].append(_apply(row, values, x))
        skipped = Counter(dict(self.skipped))
        output = []
        for row in CELL.iter_unpack(self.cells):
            p, reason = distribution(row, values)
            if reason:
                skipped[reason] += 1
                continue
            j, a, b, groups, n, vg, vn, loss = row[:8]
            factors = ((LABELS[a], "cell"), (LABELS[b], "cell"))
            winners = tuple(int(i) for i in np.flatnonzero(p.max() - p <= 1e-5))
            output.append(Completion(LABELS[j], None, tuple(map(float, p)), winners,
                                     (factors,), groups, n, vg, vn, loss))
        for answers in routes.values():
            if any(reason for _, reason in answers):
                skipped[next(reason for _, reason in answers if reason)] += 1
                continue
            first = answers[0][0]
            if len(answers) == 2:
                second = answers[1][0]
                if (first.candidates != second.candidates or
                        max(abs(np.subtract(first.weights, second.weights))) > 1e-5):
                    skipped["disagreement"] += 1
                    continue
                agree = (first.level is not None and second.level is not None
                         and abs(first.level - second.level) <= 1e-5)
                first = replace(first, factors=first.factors + second.factors,
                                level=first.level if agree else None)
            output.append(first)
        return tuple(sorted(output, key=lambda x: INDEX[x.facet])), tuple(sorted(skipped.items()))


@dataclass(frozen=True)
class SpatialRead:
    """Detached synaptic input. Predicted channels never overwrite cue blocks."""
    status: str
    query_sha: str
    field: Field
    evidence: object
    observed_levels: tuple = ()
    predictions: tuple = ()
    skipped: tuple = ()
    pins: tuple = ()
    route: str = "denied"
    execution_permitted: bool = False

    def readout(self):
        """Adaptive 256/512 state, three masks and a separate origin boundary."""
        cue = self.field.vector()
        if not self.predictions:
            return cue, self.field.mask, 0, 0
        inferred = np.zeros((64, 4), dtype="<f4")
        known = levels = 0
        for row in self.predictions:
            i = INDEX[row.facet]
            known |= 1 << i
            inferred[i, 1:] = row.weights
            if row.level is not None:
                inferred[i, 0] = row.level / 63
                levels |= 1 << i
        return np.concatenate([cue, inferred.ravel()]), self.field.mask, known, levels
