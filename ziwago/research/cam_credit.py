"""CAM-Dynamics local learning references (D4--D6; offline, opt-in).

These functions produce detached numerical evidence or weight *proposals*. They
never advance a Flat clock, debit metabolic stores, mutate an owner, deliver a
teaching signal, or install a candidate.  In particular the Genesis resource
model below is a differentiable *piecewise* reference with exogenous events;
its gradient is not an exact gradient of the hard-spike living organism.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Sequence

import numpy as np

Array = np.ndarray
_MAX_SENSITIVITY_ELEMENTS = 8_000_000


def _real(value, name, *, ndim=None):
    arr = np.asarray(value)
    if arr.dtype.kind not in "fiu" or arr.dtype.kind == "b":
        raise ValueError(f"{name} must be real numeric")
    arr = np.array(arr, dtype=np.float64, copy=True)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} rank must be {ndim}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _bool(value, name, shape):
    a = np.asarray(value)
    if a.dtype.kind != "b" or a.shape != shape:
        raise ValueError(f"{name} must have boolean dtype and shape {shape}")
    return a.copy()


def _scalar(value, name, *, lower=None, upper=None):
    a = _real(value, name, ndim=0)
    x = float(a)
    if (lower is not None and x < lower) or (upper is not None and x > upper):
        raise ValueError(f"{name} outside allowed interval")
    return x


def _series(value, name, steps, *, lower=None):
    v = _real(value, name)
    if v.ndim == 0:
        v = np.full(steps, float(v))
    if v.shape != (steps,) or (lower is not None and np.any(v < lower)):
        raise ValueError(f"{name} must be valid scalar or length-{steps} vector")
    return v


def _nonempty(a, name):
    if not a.size:
        raise ValueError(f"{name} must not be empty")


def _finite_result(*arrays):
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("nonfinite arithmetic in proposal")


def _readonly(a):
    a = np.array(a, copy=True)
    a.flags.writeable = False
    return a


def propagate_credit_trace(state_jacobians, input_jacobians, initial=None):
    """Generic causal chain rule E[t+1]=F_s[t] E[t]+F_theta[t].

    Parameters are explicit exogenous local Jacobians. ``input_jacobians``
    may already include F_v E_v via a separate observed spike surrogate.
    Returns a [T+1, state_dim, parameter_dim] float64 trace, not BPTT.
    """
    a = _real(state_jacobians, "state_jacobians", ndim=3)
    b = _real(input_jacobians, "input_jacobians", ndim=3)
    t, n, k = b.shape
    if not t or not n or not k or a.shape != (t, n, n):
        raise ValueError("incompatible nonempty Jacobians")
    if (t + 1) * n * k > _MAX_SENSITIVITY_ELEMENTS:
        raise ValueError("split large traces into bounded owner-local windows")
    e = np.zeros((n, k)) if initial is None else _real(initial, "initial", ndim=2)
    if e.shape != (n, k):
        raise ValueError("incompatible initial eligibility")
    trace = [e.copy()]
    with np.errstate(over="ignore", invalid="ignore"):
        for at, bt in zip(a, b):
            e = at @ e + bt
            _finite_result(e)
            trace.append(e)
    return np.stack(trace)


@dataclass(frozen=True)
class STPTrace:
    resources: Array  # [T+1, post, pre], entry resource before each read
    resource_sensitivity: Array  # [T+1, post, pre, P]
    drives: Array  # [T, post], plain effective-weight drive, no dendritic gate
    direct_sensitivity: Array  # [T, post, P], d/dtheta holding resource fixed
    state_sensitivity: Array  # [T, post, P], chain through the resource
    branch_kinks: Array  # [T, post, pre, P], ambiguous clamp derivative
    drive_valid: Array  # [T, post, P], conservative no-ambiguous-history flag
    resource_order: str

    @property
    def sensitivity(self):
        return self.direct_sensitivity + self.state_sensitivity

    def gradient(self, output_errors):
        """Compute a summed supplied-loss derivative, excluding no hidden paths.

        Reject nonzero error through marked kink history rather than silently
        selecting a subgradient. The errors must be dL/ddrive, not logits,
        or a target label supplied before an actual teaching event.
        """
        err = _real(output_errors, "output_errors", ndim=2)
        if err.shape != self.drives.shape:
            raise ValueError("output errors must match measured drives")
        if np.any((err[:, :, None] != 0.0) & ~self.drive_valid):
            raise ValueError("use directional finite differences at clamp boundaries")
        with np.errstate(over="ignore", invalid="ignore"):
            direct = np.einsum("to,top->p", err, self.direct_sensitivity)
            state = np.einsum("to,top->p", err, self.state_sensitivity)
        _finite_result(direct, state, direct + state)
        return direct + state, direct, state


def _clamped(x, derivative, low, high):
    # Central derivative is ambiguous at a kink only for a live direction.
    boundary = ((x == low) | (x == high))[..., None]
    kink = boundary & (derivative != 0.0)
    interior = ((x > low) & (x < high))[..., None]
    return np.clip(x, low, high), np.where(interior, derivative, 0.0), kink


def stp_resource_trace(pre_events, weights, resource, mask, *, pre_sensitivity=None,
                       weight_sensitivity=None, initial_sensitivity=None,
                       dt=1.0, glutamine_rate=1.0, stp_gain=1.0,
                       resource_order="recover_then_spend"):
    """Piecewise GenesisSynapse resource sensitivity under recorded events.

    Reads use the resource *entering* each step. After read, the native
    externally-clocked path recovers and spends; the historical standalone
    path spends and recovers. At dt=0, advance_time is a no-op. We model only
    the public resource equations and plain `(w_slow + w_fast) * mask * u *
    stp_gain` contraction in float64. No claims of native rounding parity,
    other gates, weight evolution, internally caused spikes, or owner updates.

    ``pre_sensitivity`` is an explicit [T, pre, P] upstream derivative (e.g.
    from an independent differentiable surrogate), optional ``weight_sensitivity``
    is [post, pre, P], and ``initial_sensitivity`` has the same shape. All
    share P directional parameters. No sensitivity supplied means P=1, zero.
    Hard clamp boundaries with nonzero derivatives are reported as ambiguous;
    their subsequent history is conservatively disqualified for gradient use.
    """
    x = _real(pre_events, "pre_events", ndim=2)
    w = _real(weights, "weights", ndim=2)
    u = _real(resource, "resource", ndim=2)
    t, ni = x.shape
    no, nwi = w.shape
    if not t or not ni or not no or nwi != ni or u.shape != w.shape:
        raise ValueError("invalid resource/event geometry")
    m = _bool(mask, "mask", w.shape)
    if np.any((x < 0) | (x > 1)) or np.any((u < .05) | (u > 1)):
        raise ValueError("expected spike fractions [0,1] and resources [.05,1]")
    if resource_order not in ("recover_then_spend", "spend_then_recover"):
        raise ValueError("unknown resource order")
    dt = _series(dt, "dt", t, lower=0.)
    gln = _series(glutamine_rate, "glutamine_rate", t, lower=0.)
    gain = _series(stp_gain, "stp_gain", t, lower=0.)
    sens_inputs = ((pre_sensitivity, x.shape, "pre_sensitivity"),
                   (weight_sensitivity, w.shape, "weight_sensitivity"),
                   (initial_sensitivity, w.shape, "initial_sensitivity"))
    parsed = []; p = None
    for value, shape, name in sens_inputs:
        a = None if value is None else _real(value, name, ndim=len(shape) + 1)
        if a is not None:
            if a.shape[:-1] != shape or a.shape[-1] == 0 or (p is not None and a.shape[-1] != p):
                raise ValueError("incompatible sensitivity geometry")
            p = a.shape[-1]
        parsed.append(a)
    p = 1 if p is None else p
    if (t + 1) * (no * ni + ni + 3 * no) * p > _MAX_SENSITIVITY_ELEMENTS:
        raise ValueError("split large traces into bounded owner-local windows")
    dx, dw, du = (a if a is not None else np.zeros(shape + (p,))
                  for a, (_, shape, _) in zip(parsed, sens_inputs))
    live = ~np.zeros_like(du, dtype=bool)
    u_trace = [u.copy()]; du_trace = [du.copy()]
    outputs = []; direct = []; state = []; kinks = []; valid = []
    mw = w * m
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(t):
            # Output derivative holding u fixed versus sensitivity retained in u.
            y = gain[i] * ((mw * u) @ x[i])
            d = gain[i] * ((mw * u) @ dx[i] + np.einsum("oip,oi,i->op", dw, m * u, x[i]))
            s = gain[i] * np.einsum("oi,oip,i->op", mw, du, x[i])
            _finite_result(y, d, s, d + s)
            outputs.append(y); direct.append(d); state.append(s)
            # Any history kink relevant to nonzero transmission blocks gradient.
            relevant = (m & (w != 0) & (x[i][None, :] != 0) & (gain[i] != 0))[..., None]
            valid.append(~np.any(~live & relevant, axis=1))
            current_kink = np.zeros_like(du, dtype=bool)
            if dt[i] > 0.0:
                rec = -math.expm1(-float(dt[i]) * float(gln[i]) / 500.0)
                spent = x[i][None, :] * m
                dspent = m[..., None] * dx[i][None, ...]
                # Preserve masked contacts: they cannot spend or transmit.
                spent, dspent, kb = _clamped(spent, dspent, 0., 1.)
                current_kink |= kb
                if resource_order == "recover_then_spend":
                    u, du, kr = _clamped(u + rec * (1. - u), (1. - rec) * du, .05, 1.)
                    u, du, ks = _clamped(u - .15 * spent, du - .15 * dspent, .05, 1.)
                else:
                    u, du, ks = _clamped(u - .15 * spent, du - .15 * dspent, .05, 1.)
                    u, du, kr = _clamped(u + rec * (1. - u), (1. - rec) * du, .05, 1.)
                current_kink |= kr | ks
                live &= ~current_kink
                _finite_result(u, du)
            kinks.append(current_kink)
            u_trace.append(u.copy()); du_trace.append(du.copy())
    return STPTrace(*(np.stack(a) for a in (u_trace, du_trace, outputs, direct, state, kinks, valid)), resource_order)


@dataclass(frozen=True)
class STPFDAudit:
    analytic: Array
    central_difference: Array
    direct_only: Array
    state_term: Array
    valid: Array
    max_absolute_error: float | None


def audit_stp_finite_difference(pre_events, weights, resource, mask, pre_direction,
                                *, weight_direction=None, resource_direction=None,
                                epsilon=1e-5, **clock):
    """Directional audit of full drive trajectory. Invalid two-sided directions
    are marked unavailable. Finite perturbations may cross spike/clamp branches;
    this audits the *reference*, not native SNN gradient correctness.
    """
    h = _scalar(epsilon, "epsilon", lower=np.finfo(float).tiny)
    x = _real(pre_events, "pre_events", ndim=2)
    w = _real(weights, "weights", ndim=2)
    u = _real(resource, "resource", ndim=2)
    dx = _real(pre_direction, "pre_direction", ndim=2)
    dw = np.zeros_like(w) if weight_direction is None else _real(weight_direction, "weight_direction", ndim=2)
    du = np.zeros_like(u) if resource_direction is None else _real(resource_direction, "resource_direction", ndim=2)
    if dx.shape != x.shape or dw.shape != w.shape or du.shape != u.shape:
        raise ValueError("invalid finite-difference direction shape")
    trace = stp_resource_trace(x, w, u, mask, pre_sensitivity=dx[..., None],
                               weight_sensitivity=dw[..., None], initial_sensitivity=du[..., None], **clock)
    # Never clip the two perturbations: that silently changes the direction.
    plus_args = (x+h*dx, w+h*dw, u+h*du)
    minus_args = (x-h*dx, w-h*dw, u-h*du)
    valid = trace.drive_valid[..., 0].copy()
    if any(np.any((xx < 0) | (xx > 1)) or np.any((uu < .05) | (uu > 1))
           for xx, _, uu in (plus_args, minus_args)):
        fd = np.full_like(trace.drives, np.nan)
        valid[:] = False
    else:
        plus = stp_resource_trace(*plus_args, mask, **clock)
        minus = stp_resource_trace(*minus_args, mask, **clock)
        with np.errstate(over="ignore", invalid="ignore"):
            fd = (plus.drives - minus.drives) / (2 * h)
        _finite_result(fd)
    a = trace.sensitivity[..., 0]
    return STPFDAudit(a, fd, trace.direct_sensitivity[..., 0], trace.state_sensitivity[..., 0],
                      valid, float(np.max(np.abs(a[valid] - fd[valid]))) if valid.any() else None)


@dataclass(frozen=True)
class VectorFeedbackFit:
    coefficient: Array  # [observable_dim, feedback_error_dim]
    train_families: tuple[str, ...]
    dev_families: tuple[str, ...]
    rank: int
    numerical_rank: int
    train_rmse: float
    heldout_rmse: float
    heldout_cosine: float | None
    heldout_sign_agreement: float | None
    heldout_nonzero_targets: int
    heldout_family_rmse: dict[str, float]

    def predict(self, observable):
        a = _real(observable, "observable")
        if a.ndim not in (1, 2) or a.shape[-1] != self.coefficient.shape[0]:
            raise ValueError("invalid observable feature shape")
        with np.errstate(over="ignore", invalid="ignore"):
            y = a @ self.coefficient
        _finite_result(y)
        return y


def fit_vector_feedback(observables, teacher_errors, family_ids: Sequence[str], *,
                        train_families: Sequence[str], dev_families: Sequence[str],
                        rank: int, ridge=1e-3):
    """Reduced-rank ridge teacher fit on train families, independent dev metrics.

    Inputs are observable detached feedback predictors at their allowed exposure
    boundary; user must attest labels enter only teaching/eval. This routine
    enforces a disjoint declared partition, not semantic provenance by itself.
    A whitened SVD solves the rank-constrained no-intercept ridge regression;
    prediction sees only observable inputs, never a target or family label.
    """
    x = _real(observables, "observables", ndim=2)
    y = _real(teacher_errors, "teacher_errors", ndim=2)
    n, d = x.shape
    if not n or not d or y.shape[0] != n or not y.shape[1]:
        raise ValueError("empty or incompatible feedback arrays")
    if type(rank) is not int or not 1 <= rank <= min(d, y.shape[1]):
        raise ValueError("rank outside observable and error geometry")
    lam = _scalar(ridge, "ridge", lower=np.finfo(float).tiny)
    def families(seq, name):
        if isinstance(seq, (str, bytes)):
            raise ValueError(f"{name} is a sequence of family identifiers")
        v = tuple(seq)
        if any(not isinstance(s, str) or not s.strip() for s in v):
            raise ValueError("nonempty family identifiers required")
        return v
    ids = families(family_ids, "family_ids")
    train = families(train_families, "train_families")
    dev = families(dev_families, "dev_families")
    if len(ids) != n or not train or not dev or len(set(train)) != len(train) or len(set(dev)) != len(dev) or set(train) & set(dev) or set(ids) != set(train) | set(dev):
        raise ValueError("family partitions must be nonempty, disjoint, and cover rows")
    tr = np.isin(ids, train); de = np.isin(ids, dev)
    with np.errstate(over="ignore", invalid="ignore"):
        # SVD of the training design avoids squaring its condition number.
        ux, sx, vtx = np.linalg.svd(x[tr], full_matrices=False)
        denom = np.hypot(sx, math.sqrt(lam))
        white = (sx / denom)[:, None] * (ux.T @ y[tr])
        _finite_result(white)
        u, s, vt = np.linalg.svd(white, full_matrices=False)
        rr = min(rank, s.size)
        coefficient = (vtx.T @ (u[:, :rr] / denom[:, None])) @ (s[:rr, None] * vt[:rr])
        p = x @ coefficient
        residual = (p - y) ** 2
        _finite_result(coefficient, p, residual)
        train_rmse = math.sqrt(float(np.mean(residual[tr])))
        dev_rmse = math.sqrt(float(np.mean(residual[de])))
        pde, yde = p[de], y[de]
        scale = np.linalg.norm(pde) * np.linalg.norm(yde)
        cosine = float(np.sum(pde * yde) / scale) if scale > 0 and math.isfinite(float(scale)) else None
        nz = yde != 0
        sign = float(np.mean(np.sign(pde[nz]) == np.sign(yde[nz]))) if nz.any() else None
        family_error = {f: math.sqrt(float(np.mean(residual[np.asarray(ids) == f]))) for f in dev}
    return VectorFeedbackFit(_readonly(coefficient), train, dev, rank,
                             int(np.linalg.matrix_rank(coefficient)), train_rmse,
                             dev_rmse, cosine, sign, int(nz.sum()), family_error)


@dataclass(frozen=True)
class ConsolidationProposal:
    slow: Array
    fast: Array
    requested: Array
    applied: Array
    eligible: Array
    representation_rejected: Array
    effective_sum_equal: bool
    owner_id: str | None = None
    snapshot_sha256: str | None = None
    execution_permitted: bool = False


def _weights(slow, fast):
    a, b = np.asarray(slow), np.asarray(fast)
    if a.dtype not in (np.dtype("float32"), np.dtype("float64")) or a.dtype != b.dtype or a.ndim != 2 or not a.size or a.shape != b.shape:
        raise ValueError("matching nonempty float32/float64 [post,pre] weights required")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("weights must be finite")
    return a.copy(), b.copy()


def _bounds(bounds, name):
    a = _real(bounds, name, ndim=1)
    if a.shape != (2,) or a[0] > a[1]:
        raise ValueError("finite ordered bounds required")
    return float(a[0]), float(a[1])


def _matrix(value, name, shape, *, lower=0., upper=None):
    a = _real(value, name)
    if a.ndim == 0:
        a = np.full(shape, float(a))
    if a.shape != shape or np.any(a < lower) or (upper is not None and np.any(a > upper)):
        raise ValueError(f"{name} invalid shape or range")
    return a


def _raw_equal(a, b):
    # Per-element same-width float bits; catches +0/-0 and unlike NaNs (rejected).
    uint = np.uint32 if a.dtype == np.float32 else np.uint64
    return a.view(uint) == b.view(uint)


def propose_conservative_consolidation(slow, fast, mask, protected, admitted, *,
                                       fraction, slow_bounds, fast_bounds,
                                       max_transfer=None):
    """Conservative signed fast->slow proposal, not native SHY or sleep.

    Preserve existing masks, explicit hard protections, bounds, and an
    independently supplied replay-admitted contact mask. Transfer both
    reservoirs with equal signed debit in represented precision and verify
    materialized same-dtype pre/post sum bytes. If no such rounded move is
    found (including insufficient bound room), leave that contact unchanged.
    A per-contact ``max_transfer`` can additionally protect SOFT contacts.
    """
    a, b = _weights(slow, fast); shape = a.shape; dtype = a.dtype
    m = _bool(mask, "mask", shape)
    hard = _bool(protected, "protected", shape)
    attested = _bool(admitted, "admitted", shape)
    f = _matrix(fraction, "fraction", shape, upper=1.)
    lo_s, hi_s = _bounds(slow_bounds, "slow_bounds")
    lo_f, hi_f = _bounds(fast_bounds, "fast_bounds")
    if np.any(m & ((a < lo_s) | (a > hi_s) | (b < lo_f) | (b > hi_f))):
        raise ValueError("existing connected weights outside declared bounds")
    eligible = m & ~hard & attested
    if max_transfer is None:
        cap = np.full(shape, np.finfo(float).max)
    else:
        cap = _matrix(max_transfer, "max_transfer", shape)
    with np.errstate(over="ignore", invalid="ignore"):
        aa, bb = a.astype(float), b.astype(float)
        requested = np.where(eligible, bb * f, 0.)
        # Bound both independent reservoirs without clipping the resulting sum.
        lower = np.maximum(lo_s - aa, bb - hi_f)
        upper = np.minimum(hi_s - aa, bb - lo_f)
        magnitude = np.where(requested > 0., np.minimum(requested, upper),
                             np.where(requested < 0., np.minimum(-requested, -lower), 0.))
        magnitude = np.maximum(0., np.minimum(magnitude, cap))
        delta = np.where(eligible, np.sign(requested) * magnitude, 0.)
        sum_before = np.add(a, b, dtype=dtype)
    _finite_result(requested, delta, sum_before)
    ca, cb = a.copy(), b.copy()
    applied = np.zeros(shape, dtype=float)
    pending = delta != 0.
    # Try a geometrically smaller move if dtype rounding breaks the invariant.
    # Never force an inexact transfer or overwrite a protected bit.
    for _ in range(32):
        if not pending.any():
            break
        with np.errstate(over="ignore", invalid="ignore"):
            sa = (aa + delta).astype(dtype)
            da = sa.astype(float) - aa
            fb = (bb - da).astype(dtype)
            db = bb - fb.astype(float)
            total = np.add(sa, fb, dtype=dtype)
        good = (pending & np.isfinite(sa) & np.isfinite(fb) &
                (da != 0.) & (da == db) & (np.sign(da) == np.sign(requested)) &
                (np.abs(da) <= magnitude) & (sa >= lo_s) & (sa <= hi_s) &
                (fb >= lo_f) & (fb <= hi_f) & _raw_equal(total, sum_before))
        ca[good] = sa[good]; cb[good] = fb[good]; applied[good] = da[good]
        pending &= ~good
        delta[pending] *= .5
        pending &= delta != 0.
    rejected = (magnitude > 0.) & (applied == 0.)
    equal = bool(np.all(_raw_equal(np.add(ca, cb, dtype=dtype), sum_before)))
    if not equal or not np.all(_raw_equal(ca[~eligible], a[~eligible])) or not np.all(_raw_equal(cb[~eligible], b[~eligible])):
        raise ArithmeticError("conservation/protection invariant violated")
    return ConsolidationProposal(ca, cb, requested, applied, eligible, rejected, equal)


def _owner_key(owner_id, source_sha256, tick):
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("a nonempty explicit owner id is required")
    if not isinstance(source_sha256, str) or len(source_sha256) != 64 or any(c not in "0123456789abcdef" for c in source_sha256):
        raise ValueError("source SHA-256 must be lowercase hexadecimal")
    if type(tick) is not int or tick < 0:
        raise ValueError("explicit nonnegative physical tick required")


def _snapshot_digest(owner_id, source_sha256, tick, arrays, scalars):
    h = hashlib.sha256()
    for value in (owner_id, source_sha256, str(tick), repr(tuple(scalars))):
        b = value.encode("utf8"); h.update(len(b).to_bytes(8, "big")); h.update(b)
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(repr((a.dtype.str, a.shape)).encode("ascii")); h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class GenesisSnapshot:
    owner_id: str
    source_sha256: str
    tick: int
    slow: Array
    fast: Array
    resource: Array
    mask: Array
    protected: Array
    soft: Array
    soft_limit: float
    slow_bounds: tuple[float, float]
    fast_bounds: tuple[float, float]
    learning_enabled: bool
    externally_clocked: bool
    glutamine_rate: float
    stp_gain: float
    snapshot_sha256: str

    def audit_digest(self):
        return _snapshot_digest(self.owner_id, self.source_sha256, self.tick,
                                (self.slow, self.fast, self.resource, self.mask, self.protected, self.soft),
                                (self.soft_limit, self.slow_bounds, self.fast_bounds, self.learning_enabled,
                                 self.externally_clocked, self.glutamine_rate, self.stp_gain))


def snapshot_genesis_owner(owner, *, owner_id, source_sha256, tick):
    """Copy a tiny native GenesisSynapse snapshot without calling drive/clock.

    Source and physical tick are independently supplied by the observer; this
    does not establish their authenticity. Snapshot the owner under the caller's
    observation lock / paused fixture, not concurrently with native mutation.
    Uses the existing owner's sign and protected-contact accessors, which are
    read-only. Source arrays cannot be mutated through returned numpy values.
    """
    _owner_key(owner_id, source_sha256, tick)
    # Import lazily so plain NumPy references stay usable without torch.
    from ziwago.core.synapse import GenesisSynapse, SCAFFOLD_SOFT
    if not isinstance(owner, GenesisSynapse):
        raise ValueError("only an explicitly observed GenesisSynapse owner supported")
    def copied(value):
        return value.detach().cpu().contiguous().numpy().copy()
    slow, fast = _weights(copied(owner.w_slow), copied(owner.w_fast))
    if slow.shape != (owner.n_post, owner.n_pre):
        raise ValueError("native owner dimensions disagree")
    resource = copied(owner.u_syn)
    if resource.shape != slow.shape or resource.dtype != slow.dtype or not np.isfinite(resource).all():
        raise ValueError("invalid owner resource")
    # float32 native lower bound is the represented value .05f, slightly above .05.
    if np.any((resource < .05) | (resource > 1.)):
        raise ValueError("owner resource outside [.05,1]")
    mask = _bool(copied(owner.mask), "owner.mask", slow.shape)
    protected = _bool(copied(owner._protected_weight_mask()), "owner.protected", slow.shape)
    soft = np.zeros_like(mask)
    if bool(owner.enable_scaffold):
        scaffold = copied(owner.scaffold_state)
        if scaffold.shape != mask.shape or not np.isin(scaffold, (0, 1, 2)).all():
            raise ValueError("invalid scaffold contacts")
        soft = scaffold == SCAFFOLD_SOFT
    soft_limit = _scalar(owner.v_max_soft, "owner.v_max_soft", lower=0.)
    sb = _bounds(owner._slow_weight_bounds(), "slow bounds")
    fb = _bounds(owner._fast_weight_bounds(), "fast bounds")
    learn = bool(owner.learning_enabled); external = bool(owner.externally_clocked)
    gln = _scalar(getattr(owner, "glutamine_rate", 1.), "glutamine_rate", lower=0.)
    gain = _scalar(owner.stp_gain, "stp_gain", lower=0.)
    arrays = tuple(_readonly(a) for a in (slow, fast, resource, mask, protected, soft))
    scalars = (soft_limit, sb, fb, learn, external, gln, gain)
    digest = _snapshot_digest(owner_id, source_sha256, tick, arrays, scalars)
    return GenesisSnapshot(owner_id, source_sha256, tick, *arrays, *scalars, digest)


def stp_trace_from_snapshot(snapshot, pre_events, **sensitivities):
    """Frozen native-state adapter; candidate derivative, not runtime rollout."""
    if not isinstance(snapshot, GenesisSnapshot) or snapshot.audit_digest() != snapshot.snapshot_sha256:
        raise ValueError("owner snapshot receipt mismatch")
    return stp_resource_trace(pre_events, snapshot.slow.astype(float) + snapshot.fast,
                              snapshot.resource, snapshot.mask,
                              resource_order=("recover_then_spend" if snapshot.externally_clocked else "spend_then_recover"),
                              glutamine_rate=snapshot.glutamine_rate, stp_gain=snapshot.stp_gain,
                              **sensitivities)


@dataclass(frozen=True)
class ConsolidationEvidence:
    owner_id: str
    source_sha256: str
    snapshot_sha256: str
    observed_tick: int
    event_id: str
    replay_attested: Array
    burst_attested: Array


def propose_genesis_consolidation(snapshot, evidence, *, fraction):
    """A proposed dual-ledger capture from declared observed replay+burst evidence.

    Requires evidence at or before snapshot tick and exactly bound owner/source/
    snapshot, with a nonempty independent event identifier. It is an integrity
    gate, not evidence that the observer's declarations are physically true.
    Owner learning disabled, hard/pinned, disconnected and SOFT caps are obeyed.
    No owner-native installation or automatic promotion is permitted.
    """
    if not isinstance(snapshot, GenesisSnapshot) or snapshot.audit_digest() != snapshot.snapshot_sha256:
        raise ValueError("owner snapshot receipt mismatch")
    if not isinstance(evidence, ConsolidationEvidence):
        raise ValueError("explicit consolidation evidence required")
    _owner_key(evidence.owner_id, evidence.source_sha256, evidence.observed_tick)
    if (evidence.owner_id != snapshot.owner_id or evidence.source_sha256 != snapshot.source_sha256 or
        evidence.snapshot_sha256 != snapshot.snapshot_sha256 or evidence.observed_tick > snapshot.tick or
        not isinstance(evidence.event_id, str) or not evidence.event_id.strip()):
        raise ValueError("unmatched or future replay/burst evidence")
    shape = snapshot.slow.shape
    r = _bool(evidence.replay_attested, "replay_attested", shape)
    b = _bool(evidence.burst_attested, "burst_attested", shape)
    admitted = r & b & snapshot.learning_enabled
    caps = np.where(snapshot.soft, snapshot.soft_limit, np.finfo(float).max)
    p = propose_conservative_consolidation(snapshot.slow, snapshot.fast, snapshot.mask, snapshot.protected,
                                           admitted, fraction=fraction, slow_bounds=snapshot.slow_bounds,
                                           fast_bounds=snapshot.fast_bounds, max_transfer=caps)
    return ConsolidationProposal(p.slow, p.fast, p.requested, p.applied, p.eligible,
                                 p.representation_rejected, p.effective_sum_equal,
                                 snapshot.owner_id, snapshot.snapshot_sha256)


@dataclass(frozen=True)
class ProjectedUpdate:
    delta: Array
    requested_l2: float
    projected_l2: float
    applied_l2: float
    weighted_l1_cost: float
    protected_response_linf: float
    free_dimensions_by_row: tuple[int, ...]
    scale: float
    execution_permitted: bool = False


def project_protected_update(proposed, old_features, mutable_mask, *, budget,
                             cost=1.0, max_update=None, rcond=1e-10,
                             response_atol=1e-9):
    """Project a [post,pre] linear update away from protected old responses.

    For each row, project only mutable coordinates onto the numerical nullspace
    of the fixed old design. Use one global scale for L1 cost and coordinate caps
    so truncation does not destroy that nullspace. Recheck old response and the
    final budget. This is a linear frozen-feature proposal, not a proof of
    recurrent behavior/retention. Zero numerical nullspace is an honest result.
    """
    d = _real(proposed, "proposed", ndim=2)
    x = _real(old_features, "old_features", ndim=2)
    if not d.size or x.shape[1] != d.shape[1] or not x.shape[0]:
        raise ValueError("nonempty old response design must match update inputs")
    m = _bool(mutable_mask, "mutable_mask", d.shape)
    b = _scalar(budget, "budget", lower=0.)
    rcond = _scalar(rcond, "rcond", lower=0., upper=1.)
    tol = _scalar(response_atol, "response_atol", lower=0.)
    c = _matrix(cost, "cost", d.shape, lower=np.finfo(float).tiny)
    cap = None if max_update is None else _matrix(max_update, "max_update", d.shape)
    out = np.zeros_like(d); dims = []
    with np.errstate(over="ignore", invalid="ignore"):
        for row in range(d.shape[0]):
            idx = np.flatnonzero(m[row])
            if not idx.size:
                dims.append(0); continue
            design = x[:, idx]
            _, singular, vt = np.linalg.svd(design, full_matrices=False)
            n_rank = int(np.count_nonzero(singular > rcond*singular[0])) if singular.size else 0
            dims.append(int(idx.size - n_rank))
            if n_rank == idx.size:
                continue
            basis = vt[:n_rank]
            v = d[row, idx]
            out[row, idx] = v - basis.T @ (basis @ v)
        cost_before = float(np.sum(c * np.abs(out)))
        _finite_result(out, cost_before)
        scale = min(1., b / cost_before) if cost_before > 0 else 1.
        if cap is not None:
            nz = out != 0
            if nz.any():
                scale = min(scale, float(np.min(cap[nz]/np.abs(out[nz]))))
        # Round scale a little towards zero if floating-point multiplication
        # oversteps a stated hard budget; never clip individual coordinates.
        delta = out * scale
        actual = float(np.sum(c * np.abs(delta)))
        for _ in range(16):
            if actual <= b and (cap is None or np.all(np.abs(delta) <= cap)):
                break
            scale = math.nextafter(scale, 0.)
            delta = out * scale
            actual = float(np.sum(c * np.abs(delta)))
        response = float(np.max(np.abs(delta @ x.T)))
        l2_before = float(np.linalg.norm(d)); l2_projected = float(np.linalg.norm(out)); l2_applied = float(np.linalg.norm(delta))
    _finite_result(delta, response, actual, l2_before, l2_projected, l2_applied)
    if actual > b or (cap is not None and np.any(np.abs(delta) > cap)) or np.any(delta[~m] != 0.) or response > tol:
        raise ValueError("protected response or candidate budget cannot be certified")
    return ProjectedUpdate(delta, l2_before, l2_projected, l2_applied,
                           actual, response, tuple(dims), scale)


@dataclass(frozen=True)
class ContinualLearningMetrics:
    old_count: int
    old_observed_count: int
    positive_baseline_count: int
    baseline_unproven_indices: tuple[int, ...]
    old_unobserved_indices: tuple[int, ...]
    mean_old_drop: float | None
    mean_old_retention_ratio: float | None
    min_old_retention_ratio: float | None
    retention_pass: bool | None
    mean_new_score: float
    mean_forward_transfer: float | None
    mean_acquisition_speed_ratio: float | None


def continual_learning_metrics(old_before, old_after, new_scores, *, old_observed=None,
                               min_positive_baseline=0., retention_floor=.95,
                               fresh_scores=None, steps_to_target=None, fresh_steps=None):
    """Separate demonstrated old retention from new learning and acquisition.

    All scores are independently observed bounded behavioral scores. Unknown old
    observations are not zeros and zero/too-low baseline proves no retention.
    ``steps_to_target`` requires the independently matched positive fresh-task
    steps; ratio = fresh/current (>1 faster). No measurement means None.
    """
    before = _real(old_before, "old_before", ndim=1)
    after = _real(old_after, "old_after", ndim=1)
    new = _real(new_scores, "new_scores", ndim=1)
    _nonempty(new, "new_scores")
    if before.shape != after.shape or any(np.any((v < 0) | (v > 1)) for v in (before, after, new)):
        raise ValueError("bounded comparable scores required")
    obs = np.ones_like(before, dtype=bool) if old_observed is None else _bool(old_observed, "old_observed", before.shape)
    minimum = _scalar(min_positive_baseline, "min_positive_baseline", lower=0., upper=1.)
    floor = _scalar(retention_floor, "retention_floor", lower=0., upper=1.)
    known = obs & (before > 0) & (before >= minimum)
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = after[known] / before[known]
    _finite_result(ratio)
    old_drop = float(np.mean(before[known]-after[known])) if known.any() else None
    mean_ratio = float(np.mean(ratio)) if known.any() else None
    min_ratio = float(np.min(ratio)) if known.any() else None
    # No proof of a universal retention gate when any requested old skill lacks
    # a demonstrated baseline, even if measured skills are successful.
    passed = None if not known.any() else (False if np.any(ratio < floor) else (True if known.all() else None))
    transfer = None
    if fresh_scores is not None:
        fresh = _real(fresh_scores, "fresh_scores", ndim=1)
        if fresh.shape != new.shape or np.any((fresh < 0) | (fresh > 1)):
            raise ValueError("fresh scores must be matched bounded new-task references")
        transfer = float(np.mean(new-fresh))
    speed = None
    if steps_to_target is not None or fresh_steps is not None:
        if steps_to_target is None or fresh_steps is None:
            raise ValueError("acquisition speeds need both matched step counts")
        steps = _real(steps_to_target, "steps_to_target", ndim=1)
        fresh_n = _real(fresh_steps, "fresh_steps", ndim=1)
        if steps.shape != new.shape or fresh_n.shape != new.shape or np.any(steps <= 0) or np.any(fresh_n <= 0) or np.any(steps != np.floor(steps)) or np.any(fresh_n != np.floor(fresh_n)):
            raise ValueError("positive integral matched acquisition counts required")
        ratios = fresh_n/steps; _finite_result(ratios); speed = float(np.mean(ratios))
    return ContinualLearningMetrics(before.size, int(obs.sum()), int(known.sum()),
                                    tuple(int(i) for i in np.flatnonzero(obs & ~known)),
                                    tuple(int(i) for i in np.flatnonzero(~obs)),
                                    old_drop, mean_ratio, min_ratio, passed, float(new.mean()), transfer, speed)


@dataclass(frozen=True)
class ExposureCreditFrame:
    owner_id: str
    source_sha256: str
    physical_tick: int
    event_id: str
    dt_ms: float
    pre_event: Array
    observed: bool


def stp_trace_from_receipts(snapshot, exposure_frames: Sequence[ExposureCreditFrame], *,
                            pre_sensitivity=None, weight_sensitivity=None,
                            initial_sensitivity=None):
    """Owner- and source-bound cue trajectory adapter with strict clock order.

    Frames are explicit observer-produced receipts (not certified by this
    module), one per physical tick with observed pre-event or observed zero.
    Gaps, duplicates, unknown events and post-hoc retargeting are rejected.
    The snapshot refers to the state immediately before the first frame;
    receipt ticks denote completed exposure ticks. Resource math remains
    exogenous and float64; no clock or synaptic owner is changed.
    """
    if not isinstance(snapshot, GenesisSnapshot) or snapshot.audit_digest() != snapshot.snapshot_sha256:
        raise ValueError("owner snapshot receipt mismatch")
    frames = tuple(exposure_frames)
    if not frames:
        raise ValueError("at least one observed exposure frame required")
    x = []; dt = []; seen = set()
    for i, frame in enumerate(frames):
        if not isinstance(frame, ExposureCreditFrame):
            raise ValueError("explicit exposure receipts required")
        _owner_key(frame.owner_id, frame.source_sha256, frame.physical_tick)
        if (frame.owner_id != snapshot.owner_id or frame.source_sha256 != snapshot.source_sha256 or
            frame.physical_tick != snapshot.tick+i+1 or frame.observed is not True or
            not isinstance(frame.event_id, str) or not frame.event_id.strip() or frame.event_id in seen):
            raise ValueError("unobserved, duplicate, foreign or nonconsecutive exposure")
        seen.add(frame.event_id)
        row = _real(frame.pre_event, "pre_event", ndim=1)
        if row.shape != (snapshot.slow.shape[1],):
            raise ValueError("receipt pre-event shape mismatches owner")
        x.append(row)
        dt.append(_scalar(frame.dt_ms, "receipt dt", lower=np.finfo(float).tiny))
    return stp_trace_from_snapshot(snapshot, np.stack(x), dt=dt,
                                   pre_sensitivity=pre_sensitivity,
                                   weight_sensitivity=weight_sensitivity,
                                   initial_sensitivity=initial_sensitivity)


@dataclass(frozen=True)
class MultiscaleEligibility:
    traces: Array  # [T+1, tau, ...contact]
    valid: Array  # [T+1, ...contact], no missing observation since anchor
    update_proposal: Array  # signed local [contact]; not a native weight update
    updates_disqualified: int
    complete: bool


def multiscale_eligibility(local_prepost, admitted, observed, *, elapsed_ms,
                           taus_ms=(4.,16.,64.), coefficients=None,
                           teaching_modulator=None, initial=None):
    """Causal multi-timescale local trace on an explicit elapsed-time ledger.

    `observed` distinguishes absent data from measured silence; an unobserved
    contact invalidates all later trace-dependent proposals until a new anchor.
    `admitted` is physical participation/credit eligibility, not target-derived.
    The signed modulator is an observer-attested teaching signal per step.
    Delay, phase, topology and actual authority must be qualified externally.
    No data is imputed as an active event or used to drive a living owner.
    """
    x = _real(local_prepost, "local_prepost")
    if x.ndim < 2 or not x.size:
        raise ValueError("nonempty [time,...contact] local signal required")
    t = x.shape[0]; contact = x.shape[1:]
    a = _bool(admitted, "admitted", x.shape)
    obs = _bool(observed, "observed", x.shape)
    if np.any(a & ~obs) or np.any((x != 0.) & ~obs):
        raise ValueError("unobserved evidence must not enter the trace")
    dt = _series(elapsed_ms, "elapsed_ms", t, lower=np.finfo(float).tiny)
    tau = _real(taus_ms, "taus_ms", ndim=1)
    if not tau.size or np.any(tau <= 0.) or np.unique(tau).size != tau.size:
        raise ValueError("positive distinct trace time constants required")
    coeff = np.full(tau.shape, 1./tau.size) if coefficients is None else _real(coefficients, "coefficients", ndim=1)
    if coeff.shape != tau.shape or np.any(coeff < 0.) or not np.isclose(coeff.sum(), 1., atol=1e-12, rtol=0.):
        raise ValueError("trace coefficient simplex required")
    if (t+1)*tau.size*math.prod(contact) > _MAX_SENSITIVITY_ELEMENTS:
        raise ValueError("split large eligibility traces into owner-local windows")
    e = np.zeros((tau.size,)+contact) if initial is None else _real(initial,"initial")
    if e.shape != (tau.size,)+contact:
        raise ValueError("initial trace shape mismatch")
    mod = np.zeros(t) if teaching_modulator is None else _series(teaching_modulator, "teaching_modulator",t)
    valid = np.ones(contact, dtype=bool)
    e_trace = [e.copy()]; v_trace = [valid.copy()]
    delta = np.zeros(contact); blocked = 0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for k in range(t):
            valid &= obs[k]
            decay = np.exp(-dt[k]/tau).reshape((tau.size,) + (1,)*len(contact))
            e = e*decay + np.where(a[k], x[k], 0.)
            # Missing history does not silently become zero activity. The
            # returned validity mask explicitly disqualifies that continuation.
            if mod[k] != 0.:
                blocked += int(np.count_nonzero(~valid))
                delta += np.where(valid, mod[k]*np.tensordot(coeff,e,axes=1),0.)
            _finite_result(e,delta)
            e_trace.append(e.copy()); v_trace.append(valid.copy())
    return MultiscaleEligibility(np.stack(e_trace),np.stack(v_trace),delta,blocked,bool(valid.all()))
