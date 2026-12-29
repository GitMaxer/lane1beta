"""Bounded, detached training-only trust region (Frontier 02).

No Flat imports, monkeypatches, inference hooks or live writes. A caller owns
the authorization of local coordinates and real snapshot/restore receipts.
This module is a numerical research instrument, not a native learning law.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

MAX_DIM = 32
MAX_ROWS = 512
MAX_SWEEPS = 256
MAX_TRIALS = 12
MAX_IDENTIFIER_CHARS = 1024


@dataclass(frozen=True)
class OldRow:
    key: str  # stable case/role/route/component identity, not a target token ID
    value: float
    eventful: bool
    split: str = "train"


@dataclass(frozen=True)
class Panel:
    rows: tuple[OldRow, ...]
    receipt: str  # observation provenance; caller must authenticate


@dataclass(frozen=True)
class Anchor:
    """Fixed pre-B source observations; never rebased during B."""
    panel: Panel
    tolerances: tuple[float, ...]

    def __post_init__(self):
        _panel_values(self.panel)
        _tolerances(self.tolerances, len(self.panel.rows))


@dataclass(frozen=True)
class Readback:
    old: Panel
    origin: str  # exact same-owner snapshot ID for all trials of one write
    new_receipt: str  # same local training credit identity, including role
    new_loss: float  # genuine local training loss; lower is better
    new_eventful: bool
    restored: bool
    new_split: str = "train"


@dataclass(frozen=True)
class Policy:
    min_radius: float = 0.001
    max_radius: float = 0.2
    fd_step: float = 0.0001
    reserve: float = 0.1
    min_gain: float = 1e-10
    min_alignment: float = 0.05
    projection_tol: float = 1e-9
    max_sweeps: int = 128
    max_trials: int = 8
    recenter: bool = True  # try to rebuild reserve before relaxing it

    def __post_init__(self):
        vals = (self.min_radius, self.max_radius, self.fd_step, self.reserve,
                self.min_gain, self.min_alignment, self.projection_tol)
        if not all(_finite_scalar(x) for x in vals):
            raise ValueError("nonfinite policy")
        if not (0 < self.min_radius <= self.max_radius <= 10
                and 0 < self.fd_step <= self.max_radius
                and 0 <= self.reserve < 1 and self.min_gain > 0
                and 0 < self.min_alignment <= 1
                and 0 < self.projection_tol <= 1e-6
                and type(self.recenter) is bool
                and type(self.max_sweeps) is int and 1 <= self.max_sweeps <= MAX_SWEEPS
                and type(self.max_trials) is int and 1 <= self.max_trials <= MAX_TRIALS):
            raise ValueError("invalid bounded policy")


@dataclass(frozen=True)
class Trial:
    scale: float
    status: str
    norm: float
    old_ratio: float
    new_gain: float
    error_ratio: float
    old_receipt: str


@dataclass(frozen=True)
class Decision:
    update: tuple[float, ...]
    status: str
    next_radius: float
    readbacks: int
    trials: int
    sweeps: int
    old_ratio_before: float | None = None
    old_ratio_after: float | None = None
    new_gain: float | None = None
    linearization_error_ratio: float | None = None
    alignment: float | None = None
    trial_log: tuple[Trial, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"


class _Abstain(ValueError):
    pass


def _identifier(s):
    return type(s) is str and 0 < len(s) <= MAX_IDENTIFIER_CHARS and bool(s.strip())


def _finite_scalar(x):
    if not isinstance(x, (int, float, np.integer, np.floating)) or isinstance(x, (bool, np.bool_)):
        return False
    try:
        return math.isfinite(x)
    except (OverflowError, TypeError, ValueError):
        return False


def _panel_values(panel: Panel) -> np.ndarray:
    if (not isinstance(panel, Panel) or not _identifier(panel.receipt)
            or not isinstance(panel.rows, tuple)
            or not 1 <= len(panel.rows) <= MAX_ROWS):
        raise _Abstain("invalid_panel")
    if any(not isinstance(row, OldRow) or row.split != "train"
           or not _identifier(row.key) for row in panel.rows):
        raise _Abstain("non_training_or_invalid_old_row")
    if len({row.key for row in panel.rows}) != len(panel.rows):
        raise _Abstain("duplicate_old_row")
    if any(row.eventful is not True for row in panel.rows):
        raise _Abstain("old_event_unavailable")
    if not all(_finite_scalar(row.value) for row in panel.rows):
        raise _Abstain("invalid_old_value")
    values = np.asarray([row.value for row in panel.rows], dtype=np.float64)
    if values.shape != (len(panel.rows),) or not np.isfinite(values).all():
        raise _Abstain("invalid_old_value")
    return values


def _tolerances(tolerances, n):
    if type(tolerances) is not tuple or len(tolerances) != n or not 1 <= n <= MAX_ROWS:
        raise ValueError("one immutable bounded tolerance per old row required")
    if not all(_finite_scalar(t) for t in tolerances):
        raise ValueError("invalid tolerance scalar")
    result = np.asarray(tolerances, dtype=np.float64)
    if result.shape != (n,) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("one positive finite tolerance per old row required")
    return result


def _keys(panel):
    return tuple(row.key for row in panel.rows)


def _project(d, jac, lower, upper, radius, policy):
    """Dykstra: Euclidean projection onto slabs and an L2 ball.

    The relaxed problem always contains zero; the optional inward
    problem may be infeasible. Correction for each slab is
    stored as a scalar in its unit-normal direction (O(rows * dim) total).
    Failure to converge is not treated as a feasible answer.
    """
    norms = np.linalg.norm(jac, axis=1)
    if not np.isfinite(norms).all():
        return None, 0
    active = norms > 0
    # Zero-sensitivity rows still have to contain zero.
    if np.any(lower[~active] > 0) or np.any(upper[~active] < 0):
        return None, 0
    a = jac[active] / norms[active, None]
    with np.errstate(over="ignore", invalid="ignore"):
        lo, hi = lower[active] / norms[active], upper[active] / norms[active]
    if np.isnan(lo).any() or np.isnan(hi).any():
        return None, 0
    x = d.copy()
    p = np.zeros(len(a))
    ball_p = np.zeros_like(x)
    for sweep in range(1, policy.max_sweeps + 1):
        movement = 0.0
        for i, row in enumerate(a):
            y = x + p[i] * row
            v = float(row @ y)
            clipped = float(np.clip(v, lo[i], hi[i]))
            z = y + (clipped - v) * row
            p[i] = v - clipped
            movement = max(movement, float(np.linalg.norm(z - x)))
            x = z
        y = x + ball_p
        norm = float(np.linalg.norm(y))
        z = y * min(1.0, radius / norm) if norm > 0 else y
        ball_p = y - z
        movement = max(movement, float(np.linalg.norm(z - x)))
        x = z
        if not np.isfinite(x).all():
            return None, sweep
        if movement <= policy.projection_tol:
            # Check normalized inequalities and norm; exact readback is a
            # second, independent nonlinear admission test.
            v = a @ x
            if (np.all(v >= lo - policy.projection_tol)
                    and np.all(v <= hi + policy.projection_tol)
                    and np.linalg.norm(x) <= radius + policy.projection_tol):
                return x, sweep
    return None, policy.max_sweeps


def decide(anchor: Anchor, proposal, *,
           probe: Callable[[np.ndarray], Readback], origin: str,
           new_receipt: str, radius: float, policy: Policy = Policy()) -> Decision:
    """Find a bounded correction to a genuine native local write proposal.

    `proposal` is a vector in caller-authorized local coordinates (or an
    orthonormal local basis). `probe(delta)` must apply it to a detached
    same-origin copy, measure the complete train-only old panel and current
    eventful new-credit loss, then restore exactly. The reference panel must
    originate before learning B and remain unchanged. Caller must verify
    provenance, isolation, basis/eligibility and the realized write itself.
    No evaluation outputs or old inference substitutions are consumed here.

    At most 2*dim + max_trials + 2 probes and 2*max_sweeps projection
    sweeps; no native state is mutated here.
    Numerical/receipt failures return an explicit zero-write decision.
    """
    if not isinstance(anchor, Anchor) or not isinstance(policy, Policy):
        raise ValueError("expected Anchor and Policy")
    if not _identifier(origin) or not _identifier(new_receipt):
        raise ValueError("explicit write provenance required")
    # Admit shape and scalar domain before NumPy conversion/allocation.
    if type(proposal) is np.ndarray:
        if proposal.ndim != 1 or not 1 <= proposal.size <= MAX_DIM or proposal.dtype.kind not in "iuf":
            raise ValueError("invalid bounded local proposal array")
    elif type(proposal) in (tuple, list):
        if not 1 <= len(proposal) <= MAX_DIM or not all(_finite_scalar(x) for x in proposal):
            raise ValueError("invalid bounded local proposal scalars")
    else:
        raise ValueError("bounded ndarray or explicit scalar sequence required")
    d = np.array(proposal, dtype=np.float64, copy=True)
    if d.ndim != 1 or not 1 <= d.size <= MAX_DIM or not np.isfinite(d).all():
        raise ValueError("invalid local proposal")
    norm_d = float(np.linalg.norm(d))
    if not math.isfinite(norm_d):
        raise ValueError("proposal norm overflow")
    if not _finite_scalar(radius) or not policy.min_radius <= radius <= policy.max_radius:
        raise ValueError("radius outside policy")
    reference = _panel_values(anchor.panel)
    tol = _tolerances(anchor.tolerances, len(reference))
    n = len(d)
    zero = np.zeros_like(d)
    count = trials = sweeps = 0
    before_ratio = None
    selected = None
    trial_log = []

    def result(status, *, candidate=None, after=None, gain=None, error=None, alignment=None):
        next_radius = max(policy.min_radius, radius / 2)
        if candidate is not None:
            next_radius = (min(policy.max_radius, radius * 1.25)
                           if trials == 1 and error <= 0.1 else radius / 2)
            next_radius = max(policy.min_radius, next_radius)
        return Decision(tuple(map(float, zero if candidate is None else candidate)), status,
                        next_radius, count, trials, sweeps, before_ratio,
                        after, gain, error, alignment, tuple(trial_log))

    def evaluate(delta):
        nonlocal count
        count += 1
        # A read-only owned ndarray can re-enable writes via setflags.
        # Immutable bytes backing prevents a callback changing the supplied
        # candidate in ordinary NumPy before it reports its readback. This
        # does not authenticate a caller-created receipt or native rollback.
        arg = np.frombuffer(delta.tobytes(order="C"), dtype=np.float64)
        try:
            r = probe(arg)
            if (not isinstance(r, Readback) or r.restored is not True
                    or r.origin != origin or r.new_receipt != new_receipt):
                raise _Abstain("invalid_origin_credit_or_restore")
            if r.new_split != "train":
                raise _Abstain("non_training_new_credit")
            if r.new_eventful is not True:
                raise _Abstain("new_event_unavailable")
            if not _finite_scalar(r.new_loss):
                raise _Abstain("invalid_new_loss")
            vals = _panel_values(r.old)
            if _keys(r.old) != _keys(anchor.panel):
                raise _Abstain("old_identity_mismatch")
            ratio = (vals - reference) / tol
            if not np.isfinite(ratio).all():
                raise _Abstain("nonfinite_normalized_drift")
            return r, ratio
        except _Abstain:
            raise
        except Exception as exc:
            raise _Abstain("probe_failure") from exc

    if norm_d == 0:
        return result("zero_proposal")
    try:
        base, drift = evaluate(zero)
        before_ratio = float(np.max(np.abs(drift)))
        if before_ratio > 1:
            return result("anchor_already_violated")
        # Work in units of each row's own predeclared drift tolerance.
        jac = np.empty((len(reference), n), dtype=np.float64)
        h = min(policy.fd_step, radius / 4)
        for i in range(n):
            x = zero.copy()
            x[i] = h
            _, plus = evaluate(x)
            _, minus = evaluate(-x)
            jac[:, i] = (plus - minus) / (2 * h)
        if not np.isfinite(jac).all():
            raise _Abstain("nonfinite_jacobian")
        # Rebuild interior reserve when possible; a purely tangential step
        # at the hard boundary can repeatedly fail on second-order drift.
        # If inward constraints cannot converge within the local radius,
        # relax only the working reserve, never the actual old budget.
        bound = np.maximum(1 - policy.reserve, np.abs(drift))
        projected = None
        if policy.recenter and np.any(np.abs(drift) > 1 - policy.reserve):
            inner = np.full_like(drift, 1 - policy.reserve)
            projected, used = _project(d, jac, -inner - drift, inner - drift,
                                       radius, policy)
            sweeps += used
        if projected is None:
            projected, used = _project(d, jac, -bound - drift, bound - drift,
                                       radius, policy)
            sweeps += used
        if projected is None:
            return result("projection_not_converged")
        last_status = "no_admissible_progress"
        for k in range(policy.max_trials):
            step = projected * (0.5 ** k)
            norm = float(np.linalg.norm(step))
            if norm <= policy.projection_tol:
                last_status = "no_admissible_direction"
                break
            alignment = float((d / norm_d) @ (step / norm))
            if alignment < policy.min_alignment:
                last_status = "insufficient_native_alignment"
                break
            trials += 1
            r, actual = evaluate(step)
            ratio = float(np.max(np.abs(actual)))
            gain = base.new_loss - r.new_loss
            error = float(np.max(np.abs(actual - (drift + jac @ step))))
            if not math.isfinite(gain) or not math.isfinite(error):
                raise _Abstain("nonfinite_candidate_metric")
            if ratio > 1:
                last_status = "nonlinear_old_drift"
            elif gain < policy.min_gain:
                last_status = "no_new_credit_gain"
            elif norm > radius * (1 + 1e-12):
                last_status = "radius_violation"
            else:
                last_status = "candidate_pass"
            trial_log.append(Trial(0.5**k, last_status, norm, ratio, gain,
                                   error, r.old.receipt))
            if last_status == "candidate_pass":
                selected = (step, ratio, gain, error, alignment)
                break
        # A repeated zero trial detects some callback drift/hidden entry
        # mutation, but is NOT proof of complete physical restoration.
        repeat, again = evaluate(zero)
        if (repeat.new_loss != base.new_loss or not np.array_equal(again, drift)
                or repeat.old.rows != base.old.rows):
            return result("zero_control_mismatch")
        if selected is None:
            return result(last_status)
        step, ratio, gain, error, alignment = selected
        return result("accepted", candidate=step, after=ratio, gain=gain,
                      error=error, alignment=alignment)
    except _Abstain as exc:
        return result(str(exc))
