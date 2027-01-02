"""Experimental contextual value-of-computation router (phase 2).

Unlike the pilot, initial operator selection is learned, not a mandatory FAST
cascade. Models are conditioned on the actual predecessor stage. Group-wise
two-sided empirical residual penalties separate expected utility from robust
decision claims. They are diagnostics under distribution shift, not certified
statistical intervals. Chemistry still only constrains the metered ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Iterable

try:
    from .adaptive_routing import Feedback, Mode, Observation, Offer, _clamp, _dot, _integer, _ridge, _unit
except ImportError:
    from adaptive_routing import Feedback, Mode, Observation, Offer, _clamp, _dot, _integer, _ridge, _unit


@dataclass(frozen=True)
class ResidualBounds:
    gain_below: float
    gain_above: float
    work_below: float
    work_above: float


@dataclass(frozen=True)
class StageModel:
    predecessor: Mode | None
    mode: Mode
    gain_weights: tuple[float, ...]
    work_weights: tuple[float, ...]
    residuals: ResidualBounds
    fit_rows: int
    fit_groups: int
    cal_rows: int
    cal_groups: int


@dataclass(frozen=True)
class UtilityBounds:
    mode: Mode
    gain: float
    gain_lower: float
    gain_upper: float
    work: float
    work_lower: float
    work_upper: float
    utility: float
    utility_lower: float
    utility_upper: float


@dataclass(frozen=True)
class IntervalDecision:
    mode: Mode | None
    reason: str
    alternatives: tuple[UtilityBounds, ...]


def _quantile(values: Iterable[float], q: float) -> float:
    v = sorted(values)
    return v[max(0, min(len(v) - 1, ceil(q * len(v)) - 1))]


def _group_residuals(rows: list[Feedback], gain: tuple[float, ...], work: tuple[float, ...], q: float) -> ResidualBounds:
    grouped: dict[str, list[tuple[float, ...]]] = {}
    for r in rows:
        x = r.observation.vector(r.offer)
        predicted_gain = _clamp(_dot(gain, x), -1, 1)
        predicted_work = _clamp(_dot(work, x), 0, 1)
        grouped.setdefault(r.group, []).append((
            max(0., predicted_gain - r.gain),
            max(0., r.gain - predicted_gain),
            max(0., predicted_work - r.work_fraction),
            max(0., r.work_fraction - predicted_work),
        ))
    # Worst group q-quantile prevents a larger easy group diluting a difficult
    # group's residuals. Not a theorem for future groups/distribution shift.
    bounds = tuple(max(_quantile((v[i] for v in group), q) for group in grouped.values()) for i in range(4))
    return ResidualBounds(*bounds)


@dataclass(frozen=True)
class IntervalRouter:
    models: tuple[StageModel, ...]
    cost_penalty: float
    robust_margin: float = .0

    @classmethod
    def fit(
        cls,
        fit_rows: Iterable[Feedback],
        cal_rows: Iterable[Feedback],
        *,
        ridge_penalty: float = 1.,
        residual_quantile: float = .75,
        cost_penalty: float = .1,
        min_rows: int = 12,
        min_groups: int = 3,
        robust_margin: float = .005,
    ) -> IntervalRouter:
        if not isfinite(ridge_penalty) or ridge_penalty <= 0:
            raise ValueError("positive finite ridge_penalty required")
        _unit(residual_quantile, "residual_quantile")
        _unit(cost_penalty, "cost_penalty")
        _unit(robust_margin, "robust_margin")
        _integer(min_rows, "min_rows", 2)
        _integer(min_groups, "min_groups", 2)
        fit, cal = tuple(fit_rows), tuple(cal_rows)
        if {r.group for r in fit} & {r.group for r in cal}:
            raise ValueError("FIT/residual CAL family leakage")
        models = []
        for predecessor in (None, *Mode):
            for mode in Mode:
                if predecessor is not None and mode <= predecessor:
                    continue
                tr = [r for r in fit if r.observation.current == predecessor and r.offer.mode == mode]
                cr = [r for r in cal if r.observation.current == predecessor and r.offer.mode == mode]
                tgroups, cgroups = len({r.group for r in tr}), len({r.group for r in cr})
                if len(tr) < min_rows or len(cr) < min_rows or min(tgroups, cgroups) < min_groups:
                    continue
                gain = _ridge([(r.observation.vector(r.offer), r.gain) for r in tr], ridge_penalty)
                work = _ridge([(r.observation.vector(r.offer), r.work_fraction) for r in tr], ridge_penalty)
                models.append(StageModel(predecessor, mode, gain, work, _group_residuals(cr, gain, work, residual_quantile),
                                         len(tr), tgroups, len(cr), cgroups))
        return cls(tuple(models), cost_penalty, robust_margin)

    def estimate(self, obs: Observation, offer: Offer) -> UtilityBounds | None:
        if not obs.eligible(offer):
            return None
        model = next((m for m in self.models if m.predecessor == obs.current and m.mode == offer.mode), None)
        if model is None:
            return None
        x = obs.vector(offer)
        bounds = model.residuals
        gain = _clamp(_dot(model.gain_weights, x), -1, 1)
        low_gain, high_gain = max(-1., gain - bounds.gain_below), min(1., gain + bounds.gain_above)
        fraction = _clamp(_dot(model.work_weights, x), 0, 1)
        quota = obs.quota(offer)
        work = fraction * quota
        low_work = max(0., fraction - bounds.work_below) * quota
        high_work = min(1., fraction + bounds.work_above) * quota
        penalty = self.cost_penalty / obs.budget_total
        return UtilityBounds(offer.mode, gain, low_gain, high_gain, work, low_work, high_work,
                             gain - penalty * work, low_gain - penalty * high_work, high_gain - penalty * low_work)

    def choose(self, obs: Observation, offers: Iterable[Offer], *, fallback: Mode | None, robust: bool) -> IntervalDecision:
        """Choose by expected value or by robust dominance; unsupported => fallback.

        A pre-query action is mandatory when any offer is affordable. A
        continuation may stop only under the chosen policy's criterion.
        In robust mode, unmodelled alternatives prevent the all-upper stop
        rule and use a fixed fallback. Comparator must be an eligible mode.
        """
        if type(robust) is not bool:
            raise ValueError("robust must be boolean")
        eligible = {}
        seen: set[Mode] = set()
        for o in offers:
            if o.mode in seen:
                raise ValueError("duplicate offer")
            seen.add(o.mode)
            if obs.eligible(o):
                eligible[o.mode] = o
        if fallback is not None and fallback not in eligible:
            raise ValueError("ineligible fallback")
        estimated = tuple(sorted(
            filter(None, (self.estimate(obs, o) for o in eligible.values())),
            key=lambda e: (-e.utility, e.work, int(e.mode)),
        ))
        if not eligible:
            return IntervalDecision(None, "no_affordable_offer", estimated)
        if fallback is None and robust:
            fallback = max(eligible)
        if fallback is None and obs.current is None:
            # At least one query read; do not make unsupported no-read claims.
            fallback = min(eligible)
        if not estimated:
            return IntervalDecision(fallback, "unsupported_fixed_fallback", estimated)
        if not robust:
            best = estimated[0]
            if best.utility > 0:
                return IntervalDecision(best.mode, "positive_expected_gain", estimated)
            if obs.current is not None:
                return IntervalDecision(None, "nonpositive_expected_gain", estimated)
            return IntervalDecision(fallback, "initial_read_fixed_fallback", estimated)
        if obs.current is not None and len(estimated) == len(eligible) and max(e.utility_upper for e in estimated) <= 0:
            return IntervalDecision(None, "all_empirical_upper_utilities_nonpositive", estimated)
        incumbent = next((e for e in estimated if e.mode == fallback), None)
        if fallback is not None and incumbent is None:
            return IntervalDecision(fallback, "unmodelled_static_comparator", estimated)
        # Require lower utility to dominate the comparator's upper bound,
        # not merely its mean. If intervals overlap, hold the static policy.
        contenders = [e for e in estimated if e.utility_lower > 0 and
                      (incumbent is None or e.mode == fallback or e.utility_lower >= incumbent.utility_upper + self.robust_margin)]
        if contenders:
            choice = max(contenders, key=lambda e: (e.utility_lower, -e.work, -int(e.mode)))
            return IntervalDecision(choice.mode, "empirical_lower_utility_dominates" if choice.mode != fallback else "static_comparator_positive_lower", estimated)
        return IntervalDecision(fallback, "overlap_fixed_fallback", estimated)
