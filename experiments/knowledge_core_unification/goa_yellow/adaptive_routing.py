"""Experimental, read-only GOA operator routing.

The policy learns from independently verified changes in answer quality, not
operator activity. Observations contain only pre-action diagnostics. A learned
score has no authority to establish a fact, promote a hypothesis, or spend a
physical event. All operators must charge the work ledger *before* work.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from math import ceil, isfinite, sqrt
from typing import Callable, Generic, Iterable, Mapping, TypeVar


class Mode(IntEnum):
    FAST = 0
    LOCAL = 1
    STRUCTURAL = 2
    DEEP = 3


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _unit(value: float, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite in [0,1]")
    return float(value)


@dataclass(frozen=True)
class Signals:
    """Pre-action query/receipt diagnostics, never ground-truth labels."""
    uncertainty: float
    novelty: float
    complexity: float
    unresolved: float
    conflict: float
    context_fit: float
    branching: float
    evidence: float

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _unit(getattr(self, name), name)

    def vector(self) -> tuple[float, ...]:
        return tuple(float(getattr(self, name)) for name in self.__dataclass_fields__)


@dataclass(frozen=True)
class Offer:
    """Bounded operator call; min_work must be affordable before execution."""
    mode: Mode
    max_work: int
    min_work: int = 1

    def __post_init__(self) -> None:
        if type(self.mode) is not Mode:
            raise ValueError("mode must be a Mode")
        _integer(self.max_work, "max_work", 1)
        _integer(self.min_work, "min_work", 1)
        if self.min_work > self.max_work:
            raise ValueError("min_work exceeds max_work")


@dataclass(frozen=True)
class Observation:
    signals: Signals
    current: Mode | None
    budget_total: int
    budget_remaining: int

    def __post_init__(self) -> None:
        if not isinstance(self.signals, Signals):
            raise ValueError("signals must be a Signals")
        if self.current is not None and type(self.current) is not Mode:
            raise ValueError("current must be a Mode or None")
        _integer(self.budget_total, "budget_total", 1)
        _integer(self.budget_remaining, "budget_remaining")
        if self.budget_remaining > self.budget_total:
            raise ValueError("remaining exceeds total")

    def quota(self, offer: Offer) -> int:
        return min(offer.max_work, self.budget_remaining)

    def eligible(self, offer: Offer) -> bool:
        return (self.current is None or offer.mode > self.current) and self.quota(offer) >= offer.min_work

    def vector(self, offer: Offer) -> tuple[float, ...]:
        s = self.signals
        current = tuple(float(self.current == mode) for mode in Mode)
        return (
            1.0, *s.vector(), *current,
            self.budget_remaining / self.budget_total,
            self.quota(offer) / self.budget_total,
            s.complexity * s.unresolved,
            s.conflict * s.uncertainty,
            s.context_fit * s.evidence,
        )


def resource_cap(base_cap: int, *, atp_q8: int, ado_q8: int) -> int:
    """Optional *resource-only* modulation; caller must validate chemistry receipt.

    This monotone integer map never enlarges the original cap. It is not a
    physiological model and must not be used as evidence for a conclusion.
    """
    _integer(base_cap, "base_cap")
    for value, name in ((atp_q8, "atp_q8"), (ado_q8, "ado_q8")):
        _integer(value, name)
        if value > 256:
            raise ValueError(f"{name} exceeds Q8 unit interval")
    return base_cap * atp_q8 * (256 - ado_q8) // (256 * 256)


class BudgetExceeded(RuntimeError):
    """Raised before an uncharged action can run."""


class WorkQuota:
    __slots__ = ("_limit", "_used", "_closed")

    def __init__(self, limit: int):
        self._limit = _integer(limit, "limit")
        self._used = 0
        self._closed = False

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return self._limit - self._used

    def try_charge(self, units: int = 1) -> bool:
        _integer(units, "units", 1)
        if self._closed:
            raise RuntimeError("quota closed")
        if units > self.remaining:
            return False
        self._used += units
        return True

    def charge(self, units: int = 1) -> None:
        if not self.try_charge(units):
            raise BudgetExceeded("operator quota exhausted before work")

    def _seal(self) -> None:
        self._closed = True


@dataclass(frozen=True)
class WorkReceipt:
    mode: Mode
    limit: int
    charged: int
    completed: bool

    def __post_init__(self) -> None:
        if type(self.mode) is not Mode:
            raise ValueError("receipt mode must be a Mode")
        _integer(self.limit, "limit", 1)
        _integer(self.charged, "charged")
        if self.charged > self.limit or type(self.completed) is not bool:
            raise ValueError("invalid work receipt")


T = TypeVar("T")


@dataclass(frozen=True)
class Execution(Generic[T]):
    value: T
    receipt: WorkReceipt


class WorkLedger:
    """Query-local ledger; a failed invocation retains all work already charged.

    This enforces a count of explicitly metered units, not wall time or joules.
    Trusted operators must charge each unit before executing it.
    """
    __slots__ = ("_limit", "_used", "_receipts", "_busy")

    def __init__(self, limit: int):
        self._limit = _integer(limit, "limit")
        self._used = 0
        self._receipts: list[WorkReceipt] = []
        self._busy = False

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return self._limit - self._used

    @property
    def receipts(self) -> tuple[WorkReceipt, ...]:
        return tuple(self._receipts)

    def execute(self, offer: Offer, operation: Callable[[WorkQuota], T]) -> Execution[T]:
        if self._busy:
            raise RuntimeError("nested ledger execution")
        limit = min(offer.max_work, self.remaining)
        if limit < offer.min_work:
            raise BudgetExceeded("offer not affordable")
        quota = WorkQuota(limit)
        self._busy = True
        completed = False
        try:
            value = operation(quota)
            completed = True
        finally:
            quota._seal()
            self._used += quota.used
            receipt = WorkReceipt(offer.mode, limit, quota.used, completed)
            self._receipts.append(receipt)
            self._busy = False
        return Execution(value, receipt)


@dataclass(frozen=True)
class Feedback:
    """A *verified* transition, e.g. exact proof/answer scoring after execution.

    quality values may never be obtained from node counts, activity, chemistry,
    or the router's prediction. The fixture/production verifier is external.
    group identifies a whole independent task family for split isolation.
    """
    group: str
    observation: Observation
    offer: Offer
    before: float
    after: float
    receipt: WorkReceipt
    verifier: str

    def __post_init__(self) -> None:
        if not isinstance(self.group, str) or not self.group.strip():
            raise ValueError("group required")
        if not isinstance(self.verifier, str) or not self.verifier.strip():
            raise ValueError("external verifier required")
        _unit(self.before, "before")
        _unit(self.after, "after")
        if not self.observation.eligible(self.offer):
            raise ValueError("ineligible FIT action")
        if type(self.receipt.completed) is not bool or not self.receipt.completed:
            raise ValueError("completed metered action required")
        _integer(self.receipt.charged, "charged")
        _integer(self.receipt.limit, "limit", 1)
        if self.receipt.mode != self.offer.mode or self.receipt.limit != self.observation.quota(self.offer):
            raise ValueError("receipt does not bind action and quota")
        if self.receipt.charged > self.receipt.limit:
            raise ValueError("invalid work receipt")

    @property
    def gain(self) -> float:
        return self.after - self.before

    @property
    def work_fraction(self) -> float:
        return self.receipt.charged / self.receipt.limit


def _dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _ridge(rows: list[tuple[tuple[float, ...], float]], penalty: float) -> tuple[float, ...]:
    """Small positive-definite ridge solve, deterministic standard-library only."""
    p = len(rows[0][0])
    normal = [[0.0] * p for _ in range(p)]
    rhs = [0.0] * p
    for x, y in rows:
        for i in range(p):
            rhs[i] += x[i] * y
            for j in range(i + 1):
                normal[i][j] += x[i] * x[j]
    for i in range(p):
        for j in range(i):
            normal[j][i] = normal[i][j]
        normal[i][i] += penalty
    # Cholesky solve: L L^T b = rhs.
    l = [[0.0] * p for _ in range(p)]
    for i in range(p):
        for j in range(i + 1):
            v = normal[i][j] - sum(l[i][k] * l[j][k] for k in range(j))
            l[i][j] = sqrt(v) if i == j else v / l[j][j]
    fwd = [0.0] * p
    out = [0.0] * p
    for i in range(p):
        fwd[i] = (rhs[i] - sum(l[i][j] * fwd[j] for j in range(i))) / l[i][i]
    for i in range(p - 1, -1, -1):
        out[i] = (fwd[i] - sum(l[j][i] * out[j] for j in range(i + 1, p))) / l[i][i]
    return tuple(out)


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


@dataclass(frozen=True)
class ModeModel:
    mode: Mode
    gain_weights: tuple[float, ...]
    work_weights: tuple[float, ...]
    overprediction: float
    fit_count: int
    calibration_count: int


@dataclass(frozen=True)
class Estimate:
    mode: Mode
    expected_gain: float
    risk_adjusted_gain: float
    expected_work: float
    utility: float


@dataclass(frozen=True)
class Decision:
    mode: Mode | None
    estimates: tuple[Estimate, ...]
    reason: str


@dataclass(frozen=True)
class AdaptiveRouter:
    models: tuple[ModeModel, ...]
    cost_penalty: float
    risk_weight: float

    def __post_init__(self) -> None:
        _unit(self.cost_penalty, "cost_penalty")
        _unit(self.risk_weight, "risk_weight")
        seen: set[Mode] = set()
        for model in self.models:
            if type(model.mode) is not Mode or model.mode in seen:
                raise ValueError("invalid or duplicate model mode")
            seen.add(model.mode)
            for weights in (model.gain_weights, model.work_weights):
                if len(weights) != 18 or not all(isfinite(x) for x in weights):
                    raise ValueError("invalid model coefficient vector")
            if not isfinite(model.overprediction) or not 0 <= model.overprediction <= 2:
                raise ValueError("invalid empirical risk penalty")
            _integer(model.fit_count, "fit_count", 1)
            _integer(model.calibration_count, "calibration_count", 1)

    @classmethod
    def fit(
        cls,
        fit_rows: Iterable[Feedback],
        calibration_rows: Iterable[Feedback],
        *,
        ridge_penalty: float = 1.0,
        cost_penalty: float = 0.1,
        risk_weight: float = 0.25,
        residual_quantile: float = 0.75,
        min_rows: int = 8,
    ) -> AdaptiveRouter:
        """Fit only observed outcomes; validate on independent whole families.

        Empirical residual quantile is a risk penalty, not a coverage theorem.
        Inadequately supported actions are omitted rather than guessed.
        """
        if type(ridge_penalty) not in (float, int) or not isfinite(ridge_penalty) or ridge_penalty <= 0:
            raise ValueError("ridge_penalty must be positive finite")
        _unit(cost_penalty, "cost_penalty")
        _unit(risk_weight, "risk_weight")
        _unit(residual_quantile, "residual_quantile")
        _integer(min_rows, "min_rows", 2)
        fit = tuple(fit_rows)
        cal = tuple(calibration_rows)
        if {r.group for r in fit} & {r.group for r in cal}:
            raise ValueError("FIT/CAL family leakage")
        models = []
        for mode in Mode:
            tr = [r for r in fit if r.offer.mode == mode]
            cr = [r for r in cal if r.offer.mode == mode]
            if len(tr) < min_rows or len(cr) < min_rows:
                continue
            gain = _ridge([(r.observation.vector(r.offer), r.gain) for r in tr], ridge_penalty)
            work = _ridge([(r.observation.vector(r.offer), r.work_fraction) for r in tr], ridge_penalty)
            residuals = sorted(max(0.0, _clamp(_dot(gain, r.observation.vector(r.offer)), -1, 1) - r.gain) for r in cr)
            index = max(0, min(len(residuals) - 1, ceil(residual_quantile * len(residuals)) - 1))
            models.append(ModeModel(mode, gain, work, residuals[index], len(tr), len(cr)))
        return cls(tuple(models), cost_penalty, risk_weight)

    def choose(self, observation: Observation, offers: Iterable[Offer]) -> Decision:
        models = {m.mode: m for m in self.models}
        seen: set[Mode] = set()
        estimates = []
        for offer in offers:
            if offer.mode in seen:
                raise ValueError("duplicate offer")
            seen.add(offer.mode)
            if not observation.eligible(offer) or offer.mode not in models:
                continue
            model = models[offer.mode]
            vector = observation.vector(offer)
            gain = _clamp(_dot(model.gain_weights, vector), -1, 1)
            adjusted = gain - self.risk_weight * model.overprediction
            work = _clamp(_dot(model.work_weights, vector), 0, 1) * observation.quota(offer)
            utility = adjusted - self.cost_penalty * work / observation.budget_total
            estimates.append(Estimate(offer.mode, gain, adjusted, work, utility))
        estimates.sort(key=lambda e: (-e.utility, e.expected_work, int(e.mode)))
        ordered = tuple(estimates)
        if not ordered:
            return Decision(None, ordered, "no_supported_affordable_escalation")
        if ordered[0].utility <= 0:
            return Decision(None, ordered, "expected_gain_does_not_cover_risk_and_cost")
        return Decision(ordered[0].mode, ordered, "positive_verified_gain_estimate")


@dataclass(frozen=True)
class PolicyTrial:
    """Independent CAL policy-level result on a paired query and work cap."""
    group: str
    task: str
    cap: int
    work: int
    quality: float
    unsafe: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.group, str) or not self.group.strip() or not isinstance(self.task, str) or not self.task.strip():
            raise ValueError("group and task identity required")
        _integer(self.cap, "cap", 1)
        _integer(self.work, "work")
        _unit(self.quality, "quality")
        if type(self.unsafe) is not bool:
            raise ValueError("unsafe must be boolean")

    @property
    def key(self) -> tuple[str, str, int]:
        return self.group, self.task, self.cap


@dataclass(frozen=True)
class Admission:
    admitted: bool
    fallback: str | None
    reasons: tuple[str, ...]
    candidate_quality: float
    candidate_utility: float
    baseline_quality: float
    baseline_utility: float


def admit_against_baselines(
    candidate: Iterable[PolicyTrial],
    baselines: Mapping[str, Iterable[PolicyTrial]],
    *,
    cost_penalty: float = .1,
    min_net_gain: float = .005,
    group_noninferiority: bool = True,
) -> Admission:
    """Strict CAL veto with paired identities and identical per-query caps.

    This is an empirical engineering gate, not a population-wide statistical
    guarantee. A non-admitted model is diagnostic only. Choose fallback without
    looking at held results (quality first, utility second, name tie-break).
    """
    _unit(cost_penalty, "cost_penalty")
    _unit(min_net_gain, "min_net_gain")
    if type(group_noninferiority) is not bool or not baselines:
        raise ValueError("baseline controls and explicit group policy required")
    def keyed(rows: Iterable[PolicyTrial]) -> dict[tuple[str, str, int], PolicyTrial]:
        out = {}
        for row in rows:
            if row.key in out:
                raise ValueError("duplicate CAL query identity")
            out[row.key] = row
        if not out:
            raise ValueError("empty CAL cohort")
        return out
    cand = keyed(candidate)
    controls = {name: keyed(rows) for name, rows in baselines.items()}
    if any(not isinstance(name, str) or not name.strip() for name in controls):
        raise ValueError("baseline name required")
    if any(set(rows) != set(cand) for rows in controls.values()):
        raise ValueError("unpaired CAL query or budget")
    def safe(rows: Mapping) -> bool:
        return all(not r.unsafe and r.work <= r.cap for r in rows.values())
    def aggregate(rows: Mapping) -> tuple[float, float]:
        n = len(rows)
        return (sum(r.quality for r in rows.values()) / n,
                sum(r.quality - cost_penalty * r.work / r.cap for r in rows.values()) / n)
    cq, cu = aggregate(cand)
    safe_controls = {name: rows for name, rows in controls.items() if safe(rows)}
    if not safe_controls:
        return Admission(False, None, ("no_safe_static_baseline",), cq, cu, 0., 0.)
    ranked = sorted(safe_controls, key=lambda name: (-aggregate(safe_controls[name])[0], -aggregate(safe_controls[name])[1], name))
    fallback = ranked[0]
    max_quality = aggregate(safe_controls[fallback])[0]
    max_utility = max(aggregate(rows)[1] for rows in safe_controls.values())
    reasons = []
    eps = 1e-12
    if not safe(cand):
        reasons.append("candidate_unsafe_or_budget_violation")
    if cq + eps < max_quality:
        reasons.append("candidate_quality_below_static")
    if cu + eps < max_utility + min_net_gain:
        reasons.append("candidate_net_gain_below_threshold")
    if group_noninferiority:
        for group in sorted({r.group for r in cand.values()}):
            c = sum(r.quality for r in cand.values() if r.group == group)
            best = max(sum(r.quality for r in rows.values() if r.group == group) for rows in safe_controls.values())
            if c + eps < best:
                reasons.append(f"candidate_group_regret:{group}")
    return Admission(not reasons, fallback, tuple(reasons), cq, cu, max_quality, max_utility)
