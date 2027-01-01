"""Conservative one-step lower bound for a reset, first-order filtered term.

Measured outputs are available here only on fitting episodes. The relaxed
regressions never supply coefficients, validation inputs or predictions.
"""
import numpy as np


def _lag(x, k):
    if k == 0:
        return x
    z = np.zeros_like(x)
    z[:, k:] = x[:, :-k]
    return z


def filter_supports(y, core, direct, raw, *, tolerance, lags, max_decay):
    """Return possible (column, lag) pairs and the number of relaxed fits.

    If y = X b + w f + e and f[t] = a f[t-1] + (1-a) u[t-k],
    y-a*lag(y) is in span(X,lag(X),lag_k(u)) up to e-a*lag(e).
    Each lag is zero padded within a reset. The relaxed fit residual is
    therefore at most (1+max_decay)*RMS(e) for any admissible candidate.
    """
    y, core, direct, raw = (np.asarray(x, dtype=float) for x in (y, core, direct, raw))
    if (y.ndim != 2 or not y.size or core.shape != y.shape or direct.shape != y.shape
            or raw.ndim != 3 or raw.shape[:2] != y.shape or not raw.size
            or not all(np.isfinite(x).all() for x in (y, core, direct, raw))
            or not 0 <= max_decay < 1 or not 0 < tolerance < np.inf
            or type(lags) is not int or lags < 1):
        raise ValueError("invalid fitting episodes or limits")
    ones = np.ones_like(y)
    # lag(1) distinguishes the first tick of each episode from its interior.
    design = np.stack([ones, core, direct, _lag(ones, 1), _lag(core, 1),
                       _lag(direct, 1), _lag(y, 1)], axis=-1).reshape(y.size, -1)
    target = y.ravel()
    bound = (1+max_decay)*tolerance
    keep = set()
    for k in range(lags):
        shifted = _lag(raw, k)
        for j in range(raw.shape[-1]):
            x = np.column_stack((design, shifted[..., j].ravel()))
            try:
                coef, _, rank, singular = np.linalg.lstsq(x, target, rcond=None)
                if rank == x.shape[1] and singular[-1] > 1e-8*singular[0]:
                    residual = np.linalg.norm(target-x@coef)/np.sqrt(y.size)
                    guard = 1e-10*(1+np.linalg.norm(target)+singular[0]*np.linalg.norm(coef))
                    if np.isfinite(residual) and residual > bound+guard:
                        continue
            except np.linalg.LinAlgError:
                pass  # An uncertain numerical bound is not grounds for exclusion.
            keep.add((j, k))
    return frozenset(keep), lags*raw.shape[-1]
