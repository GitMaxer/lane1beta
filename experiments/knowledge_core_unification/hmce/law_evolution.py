"""Transactional, input-conditioned revisions of a verified directional recipe."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .discovery import frozen
from .geometry import unit
from .interventions import (
    MAX_ERROR,
    MIN_FACTS,
    MIN_PAIRS,
    Change,
    Trial,
    Verdict,
    _basis,
    _counts,
    _Coverage,
    _review,
    _validate,
)
from .laws import MIN_STRENGTH, LawHierarchy, Path, _normalize
from .operators import Prediction

MAX_CONTEXTS = 4
MIN_MARGIN = 0.075


@dataclass(frozen=True, eq=False)
class Boundary:
    """A signed score learnt from discovery inputs. Positive selects the new exception."""

    kind: str
    direction: np.ndarray
    threshold: float
    margin: float

    def side(self, x):
        score = x @ self.direction
        if self.direction.ndim == 2:
            score = score @ x
        distance = float(score) - self.threshold
        if abs(distance) < self.margin:
            return None
        return distance > 0


def _separate(stable, changed):
    """Select by worst training gap, never by paired review or future labels."""
    a, b = (np.stack([t.before for t in batch]) for batch in (stable, changed))
    sa, sb = _basis(a), _basis(b)
    proposals = (
        ("subspace", sb.T @ sb - sa.T @ sa),
        ("axis", b.T @ b / len(b) - a.T @ a / len(a)),
        ("direction", b.mean(axis=0) - a.mean(axis=0)),
    )
    best = None
    for kind, direction in proposals:
        scale = np.linalg.norm(direction, ord=2)
        if scale < 1e-8:
            continue
        d = direction / scale

        def scores(x, d=d):
            return x @ d if d.ndim == 1 else np.sum((x @ d) * x, axis=1)

        high = float(np.max(scores(a)))
        low = float(np.min(scores(b)))
        gap = low - high
        if gap >= 2 * MIN_MARGIN and (best is None or gap > best[0] + 1e-8):
            best = (
                gap,
                Boundary(kind, frozen(d), (low + high) / 2, max(MIN_MARGIN, gap / 4)),
            )
    return best[1] if best else None


@dataclass(frozen=True, eq=False)
class _Recipe:
    """Position IDs make it possible to revise just one use of a repeated law."""

    path: Path
    matrices: tuple
    position: int | None = None

    @classmethod
    def original(cls, lab, path):
        return cls(path, tuple(lab._matrices[i] for i in path))

    @property
    def order(self):
        return tuple(range(len(self.path)))

    def _apply(self, order, x):
        v = unit(x)
        for i in order:
            z = v @ self.matrices[i]
            if np.linalg.norm(z) < MIN_STRENGTH:
                return None
            v = unit(z)
        return v

    def error(self, t):
        """Largest individual factual or paired-effect squared error."""
        v = self._apply(self.order, t.before)
        if v is None:
            return np.inf
        error = float(np.sum((v - t.after) ** 2))
        for change, y in t.branches:
            alt = self._apply(change.rewrite(self.order), t.before)
            if alt is None:
                return np.inf
            error = max(error, float(np.sum(((alt - v) - (y - t.after)) ** 2)))
        return error

    def repair(self, position, facts):
        # Back-project endpoints through the unchanged suffix. Fit only the
        # residual of the proposed step. The orthogonal complement stays fixed
        # up to a common scale. Never overwrite the donor's matrix.
        order = self.order
        states = [self._apply(order[:position], t.before) for t in facts]
        if any(v is None for v in states):
            return None
        x = np.stack(states)
        suffix = np.eye(64)
        for m in self.matrices[position + 1 :]:
            suffix = suffix @ m
        y = np.stack([t.after for t in facts]) @ np.linalg.pinv(suffix, rcond=0.1)
        sizes = np.linalg.norm(y, axis=1, keepdims=True)
        if np.min(sizes) < 1e-8:
            return None
        current = self.matrices[position]
        residual = y / sizes - x @ current
        correction = np.linalg.pinv(x, rcond=0.02) @ residual
        updated = _normalize(current + correction)
        if updated is None:
            return None
        matrices = list(self.matrices)
        matrices[position] = updated
        return _Recipe(self.path, tuple(matrices), position)


@dataclass(frozen=True, eq=False)
class Variant:
    recipe: _Recipe
    coverage: _Coverage
    gate: Boundary | None = None

    @property
    def position(self):
        return self.recipe.position

    @property
    def path(self):
        return self.recipe.path

    def _predict(self, x, change, slot):
        order = self.recipe.order
        if change is not None:
            order = change.rewrite(order)
        value = self.coverage.apply(self.recipe, self.recipe.order, change, x)
        if value is None:
            return Prediction("outside_domain")
        trace = tuple(
            self.path[i] if i != self.position else ("local", slot, i, self.path[i])
            for i in order
        )
        return Prediction("forecast", value, trace)


@dataclass(frozen=True)
class LawUpdate:
    """On rejection model is exactly the prior snapshot, not an unreviewed candidate."""

    status: str
    model: ContextLaw
    conflicts: tuple[str, ...] = ()
    checks: tuple = ()
    _disputed: Boundary | None = field(default=None, repr=False)

    def predict(self, x, change=None):
        """Use the accepted snapshot only outside any unresolved conflict."""
        if not self.model.current:
            return Prediction("stale")
        if not self.accepted and (
            self._disputed is None or self._disputed.side(unit(x)) is not False
        ):
            return Prediction("unresolved")
        return self.model.predict(x, change)

    @property
    def accepted(self):
        return self.status in ("split", "extended")

    @property
    def execution_permitted(self):
        return False


def _enough(recipe, probes):
    counts = _counts(probes)
    return all(
        counts.get(Change("omit", i), 0) >= MIN_PAIRS for i in recipe.order
    ) and all(n >= MIN_PAIRS for n in counts.values())


def _check(recipe, facts, probes):
    if recipe is None or any(recipe.error(t) > MAX_ERROR for t in facts):
        return "fit_mismatch"
    review = _review(recipe, recipe.order, probes)
    if review.status != "supported":
        return review.status
    if any(recipe.error(t) > 4 * MAX_ERROR for t in probes):
        return "outlier"
    return "supported"


def _candidates(lab, root, facts, probes):
    # Prefer established compositions over adding parameters. Counterfactual
    # discovery branches may identify a contradiction but never train matrices.
    scores = []

    def supported(recipe, key):
        status = _check(recipe, facts, probes)
        scores.append((key, status))
        return status == "supported"

    endpoints = tuple(Trial(t.group, t.before, t.after) for t in facts)
    found = []
    for candidate in lab.screen(endpoints).candidates:
        r = _Recipe.original(lab, candidate.path)
        if supported(r, ("reuse", r.path)):
            found.append(r)
    if not found:
        for i in root.order:
            r = root.repair(i, facts)
            if supported(r, ("edit", i)):
                found.append(r)
    return found, tuple(scores)


def _route(gates, x):
    for i in reversed(range(1, len(gates))):
        decision = gates[i].side(x)
        if decision is None:
            return None
        if decision:
            return i
    return 0


@dataclass(frozen=True, eq=False)
class ContextLaw:
    """Persistent snapshots. Evolve by adding disjoint batches to a live verified law."""

    variants: tuple[Variant, ...]
    _lab: LawHierarchy = field(repr=False)
    _facts: tuple = field(repr=False)
    _probes: tuple = field(repr=False)
    _parent: ContextLaw | None = field(default=None, repr=False)

    @classmethod
    def from_verdict(cls, verdict: Verdict):
        if (
            verdict.status != "verified"
            or verdict._coverage is None
            or not verdict._evidence
            or verdict._lab is None
            or not verdict._lab.current
        ):
            raise ValueError("current verified verdict required")
        root = Variant(_Recipe.original(verdict._lab, verdict.path), verdict._coverage)
        return cls((root,), verdict._lab, *verdict._evidence)

    @property
    def execution_permitted(self):
        return False

    @property
    def current(self):
        return self._lab.current

    @property
    def gates(self):
        return tuple(v.gate for v in self.variants)

    def rollback(self):
        return self._parent if self._parent is not None else self

    def locate(self, x):
        return _route(self.gates, unit(x)) if self.current else None

    def predict(self, x, change=None):
        if not self.current:
            return Prediction("stale")
        if change is not None and type(change) is not Change:
            raise ValueError("Change required")
        v = unit(x)
        slot = _route(self.gates, v)
        if slot is None:
            return Prediction("ambiguous_context")
        return self.variants[slot]._predict(v, change, slot)

    def evolve(self, facts, probes):
        """Infer context from discrepancies on facts. Only independent probes certify it."""
        if not self.current:
            return LawUpdate("stale", self)
        if type(facts) is not tuple or type(probes) is not tuple:
            raise ValueError("trial tuples required")
        _validate(self._lab, (), self._probes + probes, discovery=self._facts + facts)
        if len(facts) < MIN_FACTS:
            return LawUpdate("insufficient_facts", self)
        root = self.variants[0].recipe
        if not _enough(root, probes):
            return LawUpdate("insufficient_interventions", self)
        known = []
        changed = []
        gates = self.gates
        for t in facts:
            slot = _route(gates, t.before)
            source = self.variants[slot].recipe if slot is not None else root
            (known if source.error(t) <= MAX_ERROR else changed).append(t)
        if not changed:
            return self._extend(facts, probes)
        conflicts = tuple(t.group for t in changed)
        if len(changed) < MIN_FACTS:
            return LawUpdate("insufficient_conflicts", self, conflicts)
        if len(self.variants) >= MAX_CONTEXTS:
            return LawUpdate("budget", self, conflicts)
        gate = _separate(self._facts + tuple(known), changed)
        if gate is None:
            return LawUpdate("inseparable", self, conflicts)
        # Rehearse all historic routes. No old episode can be reassigned or
        # fall into a new uncertainty band, including past review episodes.
        if any(gate.side(t.before) is not False for t in self._probes):
            return LawUpdate("retention", self, conflicts)
        alternate = []
        for t in probes:
            side = gate.side(t.before)
            if side is None:
                return LawUpdate("ambiguous_context", self, conflicts)
            if side:
                alternate.append(t)
            else:
                slot = _route(gates, t.before)
                if slot is None or self.variants[slot].recipe.error(t) > 4 * MAX_ERROR:
                    return LawUpdate("context_mismatch", self, conflicts)
        if not _enough(root, alternate):
            return LawUpdate("insufficient_review", self, conflicts)
        found, checks = _candidates(self._lab, root, changed, alternate)
        if len(found) != 1:
            return LawUpdate(
                "ambiguous" if found else "refuted", self, conflicts, checks, gate
            )
        r = found[0]
        coverage = _Coverage.from_probes(r, r.order, changed, alternate)
        variant = Variant(r, coverage, gate)
        model = ContextLaw(
            (*self.variants, variant),
            self._lab,
            self._facts + facts,
            self._probes + probes,
            self,
        )
        return LawUpdate("split", model, conflicts, checks)

    def _extend(self, facts, probes):
        """Increase evidence coverage without adding a variant or changing weights."""
        gates = self.gates
        if any(_route(gates, t.before) is None for t in facts + probes):
            return LawUpdate("ambiguous_context", self)
        variants = []
        for i, branch in enumerate(self.variants):

            def local(rows, i=i):
                return tuple(t for t in rows if _route(gates, t.before) == i)

            new_f, new_p = local(facts), local(probes)
            if not (new_f or new_p):
                variants.append(branch)
                continue
            r = branch.recipe
            if len(new_f) < MIN_FACTS or not _enough(r, new_p):
                return LawUpdate("insufficient_review", self)
            status = _check(r, new_f, new_p)
            if status != "supported":
                return LawUpdate(status, self)
            old_f, old_p = local(self._facts), local(self._probes)
            coverage = _Coverage.from_probes(r, r.order, old_f + new_f, old_p + new_p)
            for t in old_f + old_p:
                for change in (None, *(a for a, _ in t.branches)):
                    if (
                        branch.coverage.apply(r, r.order, change, t.before) is not None
                        and coverage.apply(r, r.order, change, t.before) is None
                    ):
                        return LawUpdate("retention", self)
            variants.append(replace(branch, coverage=coverage))
        model = ContextLaw(
            tuple(variants), self._lab, self._facts + facts, self._probes + probes, self
        )
        return LawUpdate("extended", model)
