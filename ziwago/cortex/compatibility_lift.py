"""External compatibility-constrained lift for one native cortical weight matrix.

This solves a *linear, frozen-anchor* problem, not an organism simulation:

    minimize 1/2 sum(H * delta**2)
    subject to R (release * delta) P = target,
               (release * delta) X_old = 0 (optional),
               lower_delta <= delta <= upper_delta,
               delta[immutable] = 0.

P repeats addresses modulo the input-group count; R averages addresses modulo
output groups. This is the restriction used in grouped_external_cortex.py.
`release` is optional, fixed effective native release (not learned). For native
rather than effective protected responses, set protect_effective=False.

Dykstra's cyclic projections in the positive diagonal metric H converge to the
nearest feasible point to zero when the sets intersect. Each group constraint
has disjoint edge support and an analytic projection; each protected-response
projection solves a small Gram system per output row. Clipping is the box
projection *inside* the iterative solver, never a post-hoc relaxation of the
coarse/protection constraints. A final residual and bounds check is mandatory.
No explicit dense global constraint matrix, SciPy dependency, PyTorch graph,
physical ticks, or alteration of the supplied anchor. A successful result is
an external linear proposal only, not a native acceptance receipt. Bounds and
response preservation apply to the given frozen linearization, not nonlinear
spike trajectories or all past knowledge.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


class CompatibilityLiftError(ValueError):
    """No proposal was returned. Diagnostics distinguish proven interval failure
    from convergence/numerical failures; a timeout is not proof of infeasibility.
    """

    def __init__(self, message: str, diagnostics: dict):
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class CompatibilityLiftDelta:
    delta: np.ndarray
    diagnostics: dict


@dataclass(frozen=True)
class CompatibilityLiftProposal:
    weights: np.ndarray
    delta: np.ndarray
    diagnostics: dict


def _mat_arg(value, shape, name):
    raw = np.asarray(value)
    if raw.ndim != 0 and raw.shape != shape:
        raise ValueError(f'{name} must be a scalar or exactly {shape}')
    if raw.dtype.kind not in 'fiu' or not np.isfinite(raw).all():
        raise ValueError(f'{name} must contain finite real numbers')
    out = np.broadcast_to(np.asarray(raw, dtype=np.float64), shape)
    if not np.isfinite(out).all():
        raise ValueError(f'{name} exceeds float64 range')
    return out


def _group_average(matrix, gx, gy):
    n, m = matrix.shape
    return matrix.reshape(n // gx, gx, m // gy, gy).sum((0, 2)) / (n // gx)


def _repeat_groups(groups, n, m):
    return np.tile(groups, (n // groups.shape[0], m // groups.shape[1]))


def _max_abs(a):
    return float(np.max(np.abs(a), initial=0.))


class _Problem:
    def __init__(self, target, mutable_mask, lower_delta, upper_delta,
                 protected_inputs, metric, release, protect_effective,
                 atol, rtol, pinv_rcond):
        mask = np.asarray(mutable_mask)
        if mask.ndim != 2 or mask.dtype.kind != 'b' or min(mask.shape) < 1:
            raise ValueError('mutable_mask must be a nonempty 2D boolean array')
        self.n, self.m = mask.shape
        self.mask = mask.copy()
        raw_target = np.asarray(target)
        if raw_target.ndim != 2 or min(raw_target.shape) < 1:
            raise ValueError('target must be a nonempty [post_groups, pre_groups] array')
        self.target = _mat_arg(raw_target, raw_target.shape, 'target').copy()
        self.gx, self.gy = self.target.shape
        if self.n % self.gx or self.m % self.gy:
            raise ValueError('group counts must divide native geometry')
        self.rows_per_group = self.n // self.gx
        lo = _mat_arg(lower_delta, mask.shape, 'lower_delta')
        hi = _mat_arg(upper_delta, mask.shape, 'upper_delta')
        if np.any(lo > hi) or np.any(lo > 0) or np.any(hi < 0):
            raise ValueError('delta bounds must be ordered and include the anchor (zero)')
        self.lo = np.where(mask, lo, 0.)
        self.hi = np.where(mask, hi, 0.)
        self.free = mask & (self.lo < self.hi)
        self.h = _mat_arg(metric, mask.shape, 'metric')
        if np.any(self.h <= 0):
            raise ValueError('metric must be strictly positive')
        self.inv_h = np.divide(1., self.h, out=np.zeros(mask.shape), where=self.free)
        if not np.isfinite(self.inv_h).all():
            raise ValueError('metric inverse exceeds float64 range')
        self.release = _mat_arg(1. if release is None else release, mask.shape, 'release')
        if np.any(self.release < 0):
            raise ValueError('native release must be nonnegative')
        if type(protect_effective) != bool:
            raise ValueError('protect_effective must be boolean')
        self.protect_effective = protect_effective
        self.b_release = self.release if protect_effective else np.ones(mask.shape)
        if protected_inputs is None:
            self.x_old = np.zeros((self.m, 0))
        else:
            raw = np.asarray(protected_inputs)
            if raw.ndim != 2 or raw.shape[0] != self.m:
                raise ValueError('protected_inputs must be [native_input_width, directions]')
            self.x_old = _mat_arg(raw, raw.shape, 'protected_inputs').copy()
        self.atol, self.rtol = atol, rtol
        self.gtol = atol + rtol * np.abs(self.target)
        self.a_mobility = self.release * self.inv_h / self.rows_per_group
        self.a_denom = self.group(self.a_mobility)
        self.a_inverse = np.divide(1., self.a_denom, out=np.zeros_like(self.a_denom),
                                  where=self.a_denom > 0.)
        self.b_mobility = self.b_release * self.inv_h
        # Row-local Gram inverses only: shape [native_outputs, directions, directions].
        # Avoid constructing [n*m, n*k+gx*gy] constraint maps. Users should
        # choose a small protected-input sensitivity sketch for large matrices.
        k = self.x_old.shape[1]
        if k:
            x = self.x_old
            gram = np.einsum('jk,ij,jl->ikl', x, self.b_mobility * self.b_release, x,
                             optimize=True)
            if not np.isfinite(gram).all():
                raise ValueError('protected-response Gram exceeds float64 range')
            self.b_inverse = np.linalg.pinv(gram, rcond=pinv_rcond, hermitian=True)
        else:
            self.b_inverse = None
        if not all(np.isfinite(a).all() for a in (self.a_mobility, self.a_inverse, self.b_mobility)):
            raise ValueError('projection coefficients exceed float64 range')

    def group(self, delta):
        return _group_average(self.release * delta, self.gx, self.gy)

    def protection(self, delta):
        return (self.b_release * delta) @ self.x_old

    def project_a(self, delta):
        mul = (self.target - self.group(delta)) * self.a_inverse
        return delta + self.a_mobility * _repeat_groups(mul, self.n, self.m)

    def project_b(self, delta):
        if self.b_inverse is None:
            return delta
        mul = np.einsum('ijk,ik->ij', self.b_inverse, self.protection(delta))
        return delta - self.b_mobility * (mul @ self.x_old.T)

    def project_box(self, delta):
        return np.clip(delta, self.lo, self.hi)

    def feasible(self, delta):
        return (np.isfinite(delta).all()
                and np.all(np.abs(self.group(delta) - self.target) <= self.gtol)
                and _max_abs(self.protection(delta)) <= self.atol
                and np.all(delta >= self.lo) and np.all(delta <= self.hi)
                and np.all(delta[~self.mask] == 0.))

    def diagnostic(self, delta, *, status, iterations, step):
        return dict(status=status, iterations=iterations,
                    max_group_residual=_max_abs(self.group(delta)-self.target),
                    max_protected_residual=_max_abs(self.protection(delta)),
                    max_immutable_delta=_max_abs(delta[~self.mask]),
                    max_bound_violation=max(0., float(np.max(self.lo-delta)),
                                            float(np.max(delta-self.hi))),
                    weighted_cost=float(.5*np.sum(self.h*delta**2)),
                    max_iteration_change=float(step),
                    mutable_edges=int(self.mask.sum()),
                    free_edges=int(self.free.sum()),
                    active_lower=int((self.free & (delta == self.lo)).sum()),
                    active_upper=int((self.free & (delta == self.hi)).sum()),
                    atol=self.atol, rtol=self.rtol,
                    protect_effective=self.protect_effective,
                    scope='frozen_linear_external_proposal_only')

    def preflight(self):
        # Necessary but not sufficient, because B can remove coarse freedom.
        minimum, maximum = self.group(self.lo), self.group(self.hi)
        if not (np.isfinite(minimum).all() and np.isfinite(maximum).all()):
            raise ValueError('group interval exceeds float64 range')
        if np.any(self.target < minimum-self.gtol) or np.any(self.target > maximum+self.gtol):
            diag = self.diagnostic(np.zeros(self.mask.shape), status='INFEASIBLE_COARSE_BOX',
                                   iterations=0, step=0.)
            diag['max_coarse_interval_violation'] = max(0., float(np.max(minimum-self.target)),
                                                       float(np.max(self.target-maximum)))
            raise CompatibilityLiftError('coarse target outside the native box capacity', diag)


def solve_compatibility_delta(target, mutable_mask, lower_delta, upper_delta, *,
                              protected_inputs=None, metric=1., release=None,
                              protect_effective=True, atol=1e-9, rtol=1e-7,
                              max_iterations=512, step_tol=1e-10,
                              pinv_rcond=1e-12) -> CompatibilityLiftDelta:
    """Return bounded minimum-cost *approximate-to-tolerance* native delta.

    `target` defines modulo groups; `mutable_mask` is the actual boolean native
    mask. `lower_delta`, `upper_delta`, `metric` and `release` are scalars or
    full native-shaped arrays. `protected_inputs` has shape [in_width,k]; its
    columns are train-only old input directions. Zero cap is an immutable edge.
    Returned arrays are CPU float64; every constraint is independently checked.
    Failure (including nonconvergence) raises, never returns a clipped candidate.
    """
    if type(max_iterations) != int or max_iterations < 1:
        raise ValueError('max_iterations must be a positive integer')
    for name,value in [('atol',atol),('step_tol',step_tol),('pinv_rcond',pinv_rcond)]:
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if isinstance(rtol, bool) or not math.isfinite(rtol) or rtol < 0:
        raise ValueError('rtol must be finite and nonnegative')
    if pinv_rcond >= 1:
        raise ValueError('pinv_rcond must be less than one')
    problem = _Problem(target, mutable_mask, lower_delta, upper_delta,
                       protected_inputs, metric, release, protect_effective,
                       atol, rtol, pinv_rcond)
    problem.preflight()
    x = np.zeros(problem.mask.shape)
    if problem.feasible(x):
        return CompatibilityLiftDelta(x, problem.diagnostic(x, status='SOLVED', iterations=0, step=0.))
    projections = [problem.project_a]
    if problem.b_inverse is not None:
        projections.append(problem.project_b)
    projections.append(problem.project_box)
    corrections = [np.zeros_like(x) for _ in projections]
    with np.errstate(over='ignore', invalid='ignore'):
        for iteration in range(1, max_iterations+1):
            before = x
            for i, project in enumerate(projections):
                y = x + corrections[i]
                x = project(y)
                corrections[i] = y - x
            if not np.isfinite(x).all() or not all(np.isfinite(v).all() for v in corrections):
                raise CompatibilityLiftError('nonfinite projection iterate',
                    dict(status='NUMERIC_FAILURE', iterations=iteration,
                         scope='frozen_linear_external_proposal_only'))
            step = _max_abs(x-before)
            # Exact-convex KKT structure: x + sum corrections = 0 in the
            # weighted Hilbert space, and each correction is normal to its set.
            # Only declare approximate convergence when feasible and stationary
            # to tolerance; never use step size alone as acceptance evidence.
            if step <= step_tol * (1. + _max_abs(x)) and problem.feasible(x):
                normal_residual = _max_abs(x+sum(corrections))
                diag = problem.diagnostic(x, status='SOLVED', iterations=iteration, step=step)
                diag['projection_identity_residual'] = normal_residual
                if not math.isfinite(diag['weighted_cost']) or normal_residual > atol*(1.+_max_abs(x)):
                    raise CompatibilityLiftError('unstable accumulated projection corrections',
                                                 dict(diag, status='NUMERIC_FAILURE'))
                return CompatibilityLiftDelta(x.copy(), diag)
    diag = problem.diagnostic(x, status='NOT_CONVERGED', iterations=max_iterations, step=step)
    raise CompatibilityLiftError('no certified feasible minimum-cost lift within iteration limit', diag)


def lift_native_weights(base, target, mutable_mask, lower_delta, upper_delta, *,
                        protected_inputs=None, metric=1., release=None,
                        protect_effective=True, atol=1e-9, rtol=1e-7,
                        max_iterations=512, step_tol=1e-10,
                        pinv_rcond=1e-12) -> CompatibilityLiftProposal:
    """Materialize in the anchor's NumPy dtype, then validate actual delta.

    Casting or addition to the base may change delta enough to violate the
    hard bounds or tolerance; such a result is rejected. Frozen entries are
    copied byte-for-byte, including signed zeros. No device or dtype change.
    """
    base = np.asarray(base)
    mask = np.asarray(mutable_mask)
    if base.ndim != 2 or base.shape != mask.shape or base.dtype.kind != 'f' or base.dtype.itemsize > 8:
        raise ValueError('base must be a real floating-point native matrix up to float64')
    if not np.isfinite(base).all():
        raise ValueError('base must be finite')
    result = solve_compatibility_delta(target, mask, lower_delta, upper_delta,
             protected_inputs=protected_inputs, metric=metric, release=release,
             protect_effective=protect_effective, atol=atol, rtol=rtol,
             max_iterations=max_iterations, step_tol=step_tol,pinv_rcond=pinv_rcond)
    weights = base.copy()
    changed = result.delta != 0.
    with np.errstate(over='ignore', invalid='ignore'):
        weights[changed] = (base[changed].astype(np.float64) + result.delta[changed]).astype(base.dtype)
    actual = weights.astype(np.float64) - base.astype(np.float64)
    problem = _Problem(target, mask, lower_delta, upper_delta, protected_inputs,
                       metric, release, protect_effective, atol, rtol, pinv_rcond)
    if not np.isfinite(weights).all() or not problem.feasible(actual):
        diag = problem.diagnostic(actual, status='CAST_VIOLATION',
                                  iterations=result.diagnostics['iterations'],
                                  step=result.diagnostics['max_iteration_change'])
        raise CompatibilityLiftError('materialized native dtype violates lift constraints', diag)
    diag = problem.diagnostic(actual, status='SOLVED', iterations=result.diagnostics['iterations'],
                              step=result.diagnostics['max_iteration_change'])
    diag['materialization_max_delta_error'] = _max_abs(actual-result.delta)
    diag['solver_weighted_cost'] = result.diagnostics['weighted_cost']
    return CompatibilityLiftProposal(weights, actual, diag)
