"""Directed links and calibrated operators between discovered spaces."""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .discovery import Dictionary, Space, frozen, independent
from .geometry import unit

Key = tuple[str, int]
CONTROLS = ("persistence", "center", "global", "shuffled")


@dataclass(frozen=True, eq=False)
class _Pair:
    x: np.ndarray
    y: np.ndarray
    weight: float
    target: Key | None


def _pairs(book, rows):
    """No implicit transition between two traces, or across an unknown intermediate."""
    out = defaultdict(list)
    for row in rows:
        used = set()
        keys = [book.locate(x).key for x in row.signals]
        for j, (a, b) in enumerate(itertools.pairwise(keys)):
            if a is None or a in used:
                continue
            used.add(a)
            out[a].append(_Pair(row.signals[j], row.signals[j + 1], row.weight, b))
    return out


def _lift(x, radius):
    """Degree-two features. At most 6 linear and 21 quadratic coordinates."""
    z = x / radius
    i, j = np.triu_indices(z.shape[-1])
    return np.concatenate((z, z[..., i] * z[..., j]), axis=-1)


@dataclass(frozen=True, eq=False)
class Operator:
    """Global linear, local tangent-to-tangent or quadratic tangent-to-ambient map."""

    source: Space | None
    target: Space | None
    bias: np.ndarray
    matrix: np.ndarray
    radius: float | None = None

    def apply(self, x):
        v = unit(x)
        if self.source is None:
            y = self.bias + v @ self.matrix
        elif self.radius is not None:
            y = self.bias + _lift(v @ self.source.basis, self.radius) @ self.matrix
        else:
            y = (
                self.bias
                + ((v @ self.source.basis) @ self.matrix) @ self.target.basis.T
            )
        return unit(y) if np.linalg.norm(y) > 1e-12 else v


def _fit(pairs, src=None, dst=None, shuffle=False, *, quadratic=False, penalty=0.01):
    x = np.stack([p.x for p in pairs])
    y = np.stack([p.y for p in pairs])
    w = np.array([p.weight for p in pairs])
    if shuffle:
        # A cyclic derangement leaves the marginal distribution intact.
        y = np.roll(y, 1, axis=0)
    if src is not None:
        x = x @ src.basis
    radius = None
    if quadratic:
        radius = max(1e-8, float(np.sqrt(np.average((x * x).sum(1), weights=w))))
        x = _lift(x, radius)
    mean_x = np.average(x, axis=0, weights=w)
    mean_y = np.average(y, axis=0, weights=w)
    z = x - mean_x
    delta = y - mean_y
    if dst is not None and not quadratic:
        delta = delta @ dst.basis
    ridge = z.T * w
    coef = np.linalg.solve(ridge @ z + penalty * np.eye(z.shape[1]), ridge @ delta)
    offset = mean_x @ coef
    if dst is not None and not quadratic:
        offset = offset @ dst.basis.T
    return Operator(src, dst, frozen(mean_y - offset), frozen(coef), radius)


@dataclass(frozen=True, eq=False)
class Link:
    source: Key
    target: Key
    support: int
    total: int
    validation_support: int
    validation_total: int
    status: str
    errors: tuple
    operator: Operator | None
    shuffled: Operator | None
    quadratic: Operator | None = None
    wins: int | None = None
    tail: float | None = None
    ambient: Operator | None = None


@dataclass(frozen=True, eq=False)
class Prediction:
    status: str
    vector: np.ndarray | None = None
    path: tuple = ()

    @property
    def execution_permitted(self):
        return False


def _loss(pairs, fn):
    return float(np.mean([np.sum((fn(p.x) - p.y) ** 2) for p in pairs]))


def _win_tail(wins, n):
    """Exact fair-coin upper tail. This is a stability gate, not a significance claim."""
    term = total = 1
    for j in range(1, n - wins + 1):
        term = term * (n - j + 1) // j
        total += term
    return total / (1 << n)


def _learn_link(
    book, global_map, src, dst, rows, valid, *, shared, quadratic, consistent, ambient
):
    wins = tail = None
    samples = [p for p in rows if p.target == dst]
    n = len(samples)
    hits = sum(p.target == dst for p in valid)
    a, b = book.spaces[src], book.spaces[dst]
    op = sham = poly = full = None
    errors = ()
    if n < 8:
        status = "insufficient_support"
    elif n < 0.60 * len(rows):
        status = "ambiguous_successor"
    elif not a.basis.shape[1] or not b.basis.shape[1]:
        status = "no_variation"
    else:
        op = _fit(samples, a, b)
        sham = _fit(samples, a, b, shuffle=True)
        if hits < 4 or hits < 0.60 * len(valid):
            status = "unconfirmed_link"
        else:
            # Score on ALL validation departures from src. The test target
            # is never supplied to choose a branch.
            fns = {
                "persistence": lambda x: x,
                "center": lambda x, c=b.center: c,
                "global": global_map.apply,
                "shuffled": sham.apply,
                "operator": op.apply,
            }
            loss = {k: _loss(valid, fn) for k, fn in fns.items()}
            best = min(loss[k] for k in CONTROLS)
            maps_inside = all(book.locate(op.apply(p.x)).key == dst for p in valid)
            if maps_inside and loss["operator"] + 1e-10 <= 0.9 * best:
                status = "validated"
            elif (
                shared
                and loss["global"] + 1e-10
                <= 0.9 * min(loss["persistence"], loss["center"], loss["shuffled"])
                and all(book.locate(global_map.apply(p.x)).key == dst for p in valid)
            ):
                status = "validated_shared"
            else:
                status = "no_gain" if maps_inside else "outside_space"
            if quadratic:
                poly = _fit(samples, a, b, quadratic=True)
                permuted = _fit(samples, a, b, shuffle=True, quadratic=True)
                loss["shuffled_quadratic"] = _loss(valid, permuted.apply)
                reference = min(loss.values())
                loss["quadratic"] = _loss(valid, poly.apply)
                if loss["quadratic"] + 1e-10 <= 0.9 * reference and all(
                    book.locate(poly.apply(p.x)).key == dst for p in valid
                ):
                    status = "validated_quadratic"
            if ambient:
                # A union may need more dimensions than either rank-six frame.
                full = _fit(samples, penalty=0.001)
                permuted = _fit(samples, shuffle=True, penalty=0.001)
                loss["shuffled_ambient"] = _loss(valid, permuted.apply)
                reference = min(loss.values())
                loss["ambient"] = _loss(valid, full.apply)
                if loss["ambient"] + 1e-10 <= 0.9 * reference and all(
                    book.locate(full.apply(p.x)).key == dst for p in valid
                ):
                    status = "validated_ambient"
            errors = tuple(loss.items())
    if consistent and status.startswith("validated"):
        selected = {
            "validated": op,
            "validated_quadratic": poly,
            "validated_ambient": full,
            "validated_shared": global_map,
        }[status]
        # One departure per source group. Count ties as losses.
        wins = sum(
            float(np.sum((selected.apply(p.x) - p.y) ** 2)) + 1e-10
            < float(np.sum((b.center - p.y) ** 2))
            for p in valid
        )
        tail = _win_tail(wins, len(valid))
        if tail > 0.01:
            status = "inconsistent_gain"
    return Link(
        src,
        dst,
        n,
        len(rows),
        hits,
        len(valid),
        status,
        errors,
        op,
        sham,
        poly,
        wins,
        tail,
        full,
    )


class SpaceGraph:
    """Frozen research snapshot. Production of a vector never authorizes an identity."""

    def __init__(
        self,
        fit,
        calibration=(),
        *,
        multiscale=False,
        shared=False,
        neighborhood=False,
        quadratic=False,
        consistent=False,
    ):
        independent(fit, calibration)
        if any(
            type(flag) is not bool
            for flag in (multiscale, shared, quadratic, consistent)
        ):
            raise ValueError("boolean policies required")
        if type(neighborhood) is not bool or neighborhood and multiscale:
            raise ValueError("choose one discovery method")
        self.book = (
            Dictionary.select(fit)
            if multiscale
            else Dictionary(fit, neighborhood=neighborhood)
        )
        self._compile(fit, calibration, shared, quadratic, consistent)

    def _compile(self, fit, calibration, shared, quadratic, consistent, unions=()):
        """Refit every edge against a single immutable partition."""
        train = _pairs(self.book, fit)
        cal = _pairs(self.book, calibration)
        # The global comparator sees every consecutive fit pair, including unknowns.
        all_pairs = [
            _Pair(x, y, t.weight, None)
            for t in fit
            for x, y in zip(t.signals, t.signals[1:])
        ]
        self.global_map = _fit(all_pairs) if all_pairs else None
        links = {}
        chosen = {}
        for src, rows in train.items():
            targets = dict.fromkeys(p.target for p in rows if p.target is not None)
            for dst in targets:
                edge = _learn_link(
                    self.book,
                    self.global_map,
                    src,
                    dst,
                    rows,
                    cal.get(src, []),
                    shared=shared,
                    quadratic=quadratic,
                    consistent=consistent,
                    ambient=src in unions or dst in unions,
                )
                links[src, dst] = edge
                if edge.operator is not None:
                    chosen[src] = dst
        self.links = MappingProxyType(links)
        self._chosen = MappingProxyType(chosen)

    def locate(self, signal):
        return self.book.locate(signal)

    def predict(self, signal, steps=1):
        """Autonomous composition. No next label or intermediate measurement is supplied."""
        if type(steps) is not int or not 1 <= steps <= 8:
            raise ValueError("one to eight steps required")
        x = unit(signal)
        current = self.locate(x)
        if current.key is None:
            return Prediction(current.status)
        src = current.key
        path = [src]
        for _ in range(steps):
            dst, x, reason = self._advance(src, x)
            if reason:
                return Prediction(reason, path=tuple(path))
            if self.locate(x).key != dst:
                return Prediction("outside_space", path=tuple(path))
            path.append(dst)
            src = dst
        return Prediction("forecast", x, tuple(path))

    def _advance(self, src, x):
        dst = self._chosen.get(src)
        if dst is None:
            return None, None, "no_supported_route"
        edge = self.links[src, dst]
        op = {
            "validated_shared": self.global_map,
            "validated_quadratic": edge.quadratic,
            "validated_ambient": edge.ambient,
            "validated": edge.operator,
        }.get(edge.status)
        if op is None:
            return None, None, edge.status
        return dst, op.apply(x), None

    def control(self, signal, mode):
        """One-step diagnostic comparators. No observations or membership updates."""
        x = unit(signal)
        if mode not in (*CONTROLS, "raw"):
            raise ValueError("unknown control")
        if mode == "global":
            return x if self.global_map is None else self.global_map.apply(x)
        src = self.locate(x).key
        dst = self._chosen.get(src)
        if mode == "persistence" or dst is None:
            return x
        if mode == "center":
            return self.book.spaces[dst].center
        edge = self.links[src, dst]
        return (edge.operator if mode == "raw" else edge.shuffled).apply(x)
