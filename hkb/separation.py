"""Blind temporal coordinates and conditional, strictly past-only prediction."""
from dataclasses import dataclass
from itertools import combinations, product
import numpy as np
from .temporal import rms
from .witness import Unresolved

LAGS = (1, 2, 3, 5)
START = 4


def _samples(aux, minimum):
    z = np.asarray(aux, dtype=float)
    if z.ndim != 2 or not 2 <= z.shape[1] <= 32 or len(z) < minimum or not np.isfinite(z).all():
        raise ValueError("invalid auxiliary history")
    return z


def _joint(matrices):
    """Jacobi sweeps. Maximize squared diagonal differences jointly over lags."""
    n = matrices.shape[1]
    result = np.eye(n)
    for _ in range(32):
        change = 0.
        for i, j in combinations(range(n), 2):
            a = matrices[:, i, i]-matrices[:, j, j]
            b = 2*matrices[:, i, j]
            # Maximize ||a cos(2t) + b sin(2t)||^2 with |t| <= pi/4.
            theta = .25*np.arctan2(2*(a@b), a@a-b@b)
            c, s = np.cos(theta), np.sin(theta)
            rotation = np.eye(n)
            rotation[i, i] = rotation[j, j] = c
            rotation[i, j], rotation[j, i] = -s, s
            matrices = rotation.T@matrices@rotation
            result = result@rotation
            change = max(change, abs(theta))
        if change < 1e-10:
            break
    return result, np.diagonal(matrices, axis1=1, axis2=2).T


@dataclass(frozen=True)
class Directions:
    center: tuple
    transform: tuple
    gap: float

    def project(self, aux):
        x = _samples(aux, 1)
        if x.shape[1] != len(self.center):
            raise ValueError("incompatible measurement frame")
        return (x-self.center)@np.asarray(self.transform)


def separate(aux, *, method="joint"):
    """Estimate 2–3 modes without access to the response."""
    if method not in ("one", "pca", "lag1", "joint"):
        raise ValueError("unknown separator")
    x = _samples(aux, 128)
    center = x.mean(axis=0)
    x = x-center
    eigen, axes = np.linalg.eigh(x.T@x/len(x))
    keep = eigen > max(1e-8, .0025*eigen[-1])
    rank = int(sum(keep))
    if rank not in (2, 3):
        raise Unresolved("unsupported_rank")
    frame = (axes[:, keep]/np.sqrt(eigen[keep]))[:, ::-1]
    gap = 0.
    if method == "one":
        frame = frame[:, :1]
    elif method in ("joint", "lag1"):
        z = x@frame
        matrices = []
        for lag in (LAGS if method == "joint" else (1,)):
            cov = z[lag:].T@z[:-lag]/(len(x)-lag)
            matrices.append((cov+cov.T)/2)
        rotation, profiles = _joint(np.array(matrices))
        gap = min(float(np.linalg.norm(a-b)) for a, b in combinations(profiles, 2))
        if gap < .16:
            raise Unresolved("unseparated_profiles")
        order = sorted(range(rank), key=lambda k: tuple(profiles[k]))
        frame = (frame@rotation)[:, order]
    for v in frame.T:
        if v[np.argmax(abs(v))] < 0:
            v *= -1
    return Directions(tuple(center.tolist()), tuple(map(tuple, frame.tolist())), gap)


def _features(z):
    # First output at index START. Only columns strictly before the prediction.
    return np.stack([z[START-lag:len(z)-lag, k]**degree
                     for k in range(z.shape[1]) for lag in range(1, START+1)
                     for degree in (1, 2)], axis=1)


@dataclass(frozen=True)
class Forecast:
    axes: Directions
    terms: tuple  # one (lag, degree) per axis
    coefficients: tuple

    def predict(self, aux):
        z = self.axes.project(aux)
        if len(z) <= START:
            raise ValueError("need four previous sensor readings")
        if len(self.terms) != z.shape[1]:
            raise ValueError("wrong number of components")
        y = np.full(len(z)-START, self.coefficients[0], dtype=float)
        for k, (lag, degree) in enumerate(self.terms):
            if lag not in range(1, 5) or degree not in (1, 2):
                raise ValueError("invalid causal feature")
            y += self.coefficients[k+1]*z[START-lag:len(z)-lag, k]**degree
        return y


def _fit(axes, aux, target):
    z = axes.project(aux)
    features = _features(z)
    target = target[START:]
    norm = float(target.std())
    if norm <= 1e-8:
        raise Unresolved("no_response")
    y = (target-target.mean())/norm
    center = features.mean(axis=0)
    features -= center
    gram = features.T@features
    dot = features.T@y
    # Vectorized normal equations for the small standardized feature sets.
    indices = np.array(list(product(*(range(8*j, 8*j+8) for j in range(z.shape[1])))))
    matrices = gram[indices[:, :, None], indices[:, None, :]]
    if np.max(np.linalg.cond(matrices)) > 1e7:
        raise Unresolved("ill_conditioned")
    coef = np.linalg.solve(matrices, dot[indices][..., None])[..., 0]
    scores = np.sqrt(np.maximum(0., 1.-np.sum(coef*dot[indices], axis=1)/len(y)))
    best, second = np.argsort(scores, kind="stable")[:2]
    selected = indices[best]
    weights = coef[best]*norm
    intercept = target.mean()-center[selected]@weights
    terms = tuple((int(i%8//2+1), int(i%2+1)) for i in selected)
    model = Forecast(axes, terms, (float(intercept), *weights.tolist()))
    direct = rms(model.predict(aux)-target)/norm
    if direct > .20:
        raise Unresolved("poor_fit")
    if scores[second]-direct < .025:
        raise Unresolved("ambiguous_history")
    return model, direct


@dataclass(frozen=True)
class Separation:
    status: str
    directions: Directions | None
    candidate: Forecast | None
    errors: tuple

    def predict(self, aux):
        if self.status != "predictive":
            raise Unresolved(self.status)
        return self.candidate.predict(aux)


def investigate_series(aux, target, *, train, audit, method="joint"):
    """Contiguous prefix, two forward audits. Test targets are never an input."""
    x = _samples(aux, 192)
    y = np.asarray(target, dtype=float)
    if (type(train) is not int or type(audit) is not int or train < 128 or audit < 32
            or len(x) != train+2*audit or y.shape != (len(x),) or not np.isfinite(y).all()):
        raise ValueError("need an aligned prefix and two consecutive audit windows")
    axes, model, errors = None, None, ()
    try:
        axes = separate(x[:train], method=method)
        model, error = _fit(axes, x[:train], y[:train])
        checks = []
        for start in (train, train+audit):
            truth = y[start:start+audit]
            pred = model.predict(x[start-START:start+audit])
            checks.append(rms(pred-truth)/max(float(truth.std()), 1e-8))
        errors = (error, *checks)
        if max(checks) > .22:
            raise Unresolved("audit_failed")
        status = "predictive"
    except Unresolved as exc:
        status = str(exc)
    return Separation(status, axes, model, errors)
