"""CAM-Dynamics D1--D3 / CA3 capacity references, isolated from runtime.

These operators produce diagnostics or candidate policies, never teaching,
weight writes, clock advancement, native decoder logits or release permission.
NumPy references are float64; the optional torch adapter deliberately uses
native device/dtype/operators to reproduce the unmodified CA3 computation.
A trajectory is indexed in *internal retrieval iterations*, not physical ticks.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import operator
from typing import Iterable, Literal

import numpy as np


_MAX_TRACE_BYTES = 128 * 1024**2  # bounded diagnostic, not native state budget


def _int(value, name: str, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        result = operator.index(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if result < minimum or (maximum is not None and result > maximum):
        raise ValueError(f"{name} outside permitted range")
    return result


def _scalar(value, name: str, minimum: float | None = None,
            maximum: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real scalar")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if (not math.isfinite(value) or (minimum is not None and value < minimum)
            or (maximum is not None and value > maximum)):
        raise ValueError(f"{name} outside permitted range")
    return value


def _array(value, name: str, *, ndim: int | None = None) -> np.ndarray:
    a = np.asarray(value)
    if (a.dtype.kind not in "fiu" or (ndim is not None and a.ndim != ndim)
            or a.size == 0):
        raise ValueError(f"{name} must be a non-empty real numerical array")
    a = np.array(a, dtype=np.float64, copy=True)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _weights(value, width: int, name: str) -> np.ndarray:
    a = _array(value, name, ndim=2)
    if a.shape != (width, width):
        raise ValueError(f"{name} must have shape ({width}, {width})")
    return a


def _finite_result(x: np.ndarray, name: str) -> np.ndarray:
    if not np.isfinite(x).all():
        raise ValueError(f"nonfinite {name}")
    return x


def ca3_trajectory(cue, w_auto, w_assoc, w_seq, steps: int, *,
                   cue_gain: float = .1) -> np.ndarray:
    """Native CA3 recurrence in detached float64 NumPy, including initial cue.

    This is numerical reference rather than bitwise native parity. ``steps``
    is explicitly supplied; use :func:`native_ca3_trajectory` for the actual
    owner-selected window and exact torch operator order. No targets accepted.
    Arrays are shaped ``[steps + 1, *cue.shape]``.
    """
    q = _array(cue, "cue")
    if q.ndim < 1:
        raise ValueError("cue must have a population axis")
    n = q.shape[-1]
    auto = _weights(w_auto, n, "w_auto")
    assoc_w = _weights(w_assoc, n, "w_assoc")
    seq_w = _weights(w_seq, n, "w_seq")
    t = _int(steps, "steps", 0, 4096)
    gain = _scalar(cue_gain, "cue_gain")
    if (t + 1) * q.nbytes > _MAX_TRACE_BYTES:
        raise ValueError("trajectory exceeds diagnostic byte budget")
    a = q.copy()
    states = [a.copy()]
    with np.errstate(over="ignore", invalid="ignore"):
        assoc = _finite_result(q @ assoc_w.T, "association drive")
        for _ in range(t):
            rec = _finite_result(a @ auto.T, "recurrent drive")
            seq = _finite_result(a @ seq_w.T, "sequence drive")
            drive = _finite_result(2 * rec + .35 * seq + 2 * assoc + gain * q,
                                   "CA3 total drive")
            a = np.tanh(drive)
            states.append(a.copy())
    return np.stack(states)


def native_ca3_trajectory(hippocampus, cue, cue_gain: float = .1, *,
                          max_steps: int = 4096):
    """Observe an unchanged native CA3 trajectory without calling retrieve().

    Replicates the current Hippocampus.ca3_retrieve equations and endogenous
    iteration count, but never publishes last_ca3_metrics (or writes any other
    part of the owner). All intermediate states are newly allocated tensors.
    Under identical torch/device/dtype and legal finite arithmetic, comparing
    ``(states[-1] > 0).float()`` with native ``ca3_retrieve`` should be exact.
    Diagnostic finite checks deliberately fail closed on invalid intermediate
    drives. Requires exclusive/quiescent ownership during observation, just
    like other native snapshot probes. No RNG, physics advancement or labels.
    """
    import torch  # optional for the NumPy research operators

    from ziwago.memory.hippocampus import Hippocampus

    if not isinstance(hippocampus, Hippocampus):
        raise TypeError("native probe requires a Hippocampus owner")
    h = hippocampus
    gain = _scalar(cue_gain, "cue_gain")
    max_steps = _int(max_steps, "max_steps", 2, 4096)
    with torch.no_grad():
        h._check_native_vector(cue, h.cfg.n_ca3, h.w_ca3, "CA3 retrieval cue")
        for name in ("w_ca3", "w_ca3_assoc", "w_ca3_seq"):
            w = getattr(h, name)
            if (not isinstance(w, torch.Tensor) or w.layout != torch.strided
                    or not w.is_floating_point() or w.shape != (h.cfg.n_ca3,)*2
                    or w.device != h.w_ca3.device or w.dtype != h.w_ca3.dtype
                    or not bool(torch.isfinite(w).all())):
                raise ValueError(f"invalid native {name}")
        ach = getattr(h, "_ach", 1.0)
        theta_rec = .5 * (1.0 - h.theta_osc())
        ado = float(getattr(h, "adenosine", 0.0))
        # Keep the native expression's scalar dtype/order, including a legal
        # tensor/NumPy-scalar ACh retained by Hippocampus.step.
        raw_steps = h.cfg.ca3_steps * (
            1.5 - .5 * ach + .5 * theta_rec) * (1.0 + .5 * ado)
        if not all(math.isfinite(float(v)) for v in (ach, theta_rec, ado, raw_steps)):
            raise ValueError("nonfinite native retrieval window")
        t = max(2, int(raw_steps))
        if t > max_steps:
            raise ValueError("native retrieval window exceeds diagnostic budget")
        if (t + 1) * cue.numel() * max(cue.element_size(), 4) > _MAX_TRACE_BYTES:
            raise ValueError("native trajectory exceeds diagnostic byte budget")
        a = cue.detach().clone()
        states = [a]
        assoc = cue @ h.w_ca3_assoc.t()
        if not bool(torch.isfinite(assoc).all()):
            raise ValueError("nonfinite native association drive")
        for _ in range(t):
            rec = a @ h.w_ca3.t()
            seq = a @ h.w_ca3_seq.t()
            drive = 2.0 * rec + 0.35 * seq + 2.0 * assoc + gain * cue
            if not bool(torch.isfinite(drive).all()):
                raise ValueError("nonfinite native CA3 total drive")
            a = torch.tanh(drive)
            states.append(a)
        # In native ca3_retrieve, these final RMS reductions must be finite.
        # Do not publish a trajectory as an admissible observation when the
        # exact owner would reject the same cue due to nonfinite telemetry.
        for value in (rec, seq, cue, assoc):
            rms = float(value.pow(2).mean().sqrt())
            if not math.isfinite(rms):
                raise ValueError("nonfinite native CA3 retrieval RMS")
        return torch.stack(states)


@dataclass(frozen=True)
class ReadWindow:
    """One fixed dev-selected iteration (never an inference-time oracle)."""
    step: int
    candidate_steps: tuple[int, ...]
    dev_scores: tuple[float, ...]
    objective: str
    target_encoding: str
    dev_cases: int


def _labels(targets, encoding: str) -> np.ndarray:
    y = np.asarray(targets)
    if y.dtype.kind == "b" and encoding == "binary":
        return y.copy()
    y = _array(y, "targets")
    if encoding == "binary":
        if not np.isin(y, [0, 1]).all():
            raise ValueError("targets must be binary 0/1")
    elif encoding == "bipolar":
        if not np.isin(y, [-1, 1]).all():
            raise ValueError("targets must be bipolar -1/+1")
    else:
        raise ValueError("target_encoding must be binary or bipolar")
    return y > 0


def fit_read_window(dev_trajectories, dev_targets, *, candidate_steps=None,
                    target_encoding: Literal["binary", "bipolar"] = "binary",
                    objective: Literal["bit_accuracy", "exact_match"] = "bit_accuracy") -> ReadWindow:
    """Select one iteration using labels of a supplied *development* split.

    Dev input shape [N, T, ...population...] and targets [N, ...population...].
    The default search excludes step 0 (cue-only); pass it explicitly as a
    candidate for that control. Ties choose the earliest iteration. The caller
    owns provenance and semantic family separation from final evaluation.
    """
    tr = _array(dev_trajectories, "dev trajectories")
    if tr.ndim < 3 or tr.shape[1] < 2:
        raise ValueError("dev trajectories must be [case, iteration, population...]")
    y = _labels(dev_targets, target_encoding)
    if y.shape != (tr.shape[0], *tr.shape[2:]):
        raise ValueError("dev targets must match trajectory populations")
    if objective not in ("bit_accuracy", "exact_match"):
        raise ValueError("unknown read-window objective")
    choices = (tuple(range(1, tr.shape[1])) if candidate_steps is None else
               tuple(sorted({_int(i, "candidate step", 0, tr.shape[1]-1)
                             for i in candidate_steps})))
    if not choices:
        raise ValueError("candidate steps must not be empty")
    scores = []
    for i in choices:
        correct = ((tr[:, i] > 0) == y).reshape(tr.shape[0], -1)
        if objective == "exact_match":
            scores.append(float(correct.all(axis=1).mean()))
        else:
            scores.append(float(correct.mean()))
    best = choices[int(np.argmax(scores))]
    return ReadWindow(best, choices, tuple(scores), objective, target_encoding, tr.shape[0])


def read_at_window(trajectory, policy: ReadWindow):
    """Read with a fixed policy and *no* label. Reject unavailable iterations.

    Accepts NumPy or torch trajectory. NumPy uses detached float64 reference
    arithmetic; torch output retains input dtype/device. The caller may apply
    the normal native binary threshold.
    """
    if not isinstance(policy, ReadWindow):
        raise TypeError("fixed read policy required")
    if hasattr(trajectory, "detach"):
        import torch
        if (not isinstance(trajectory, torch.Tensor) or trajectory.ndim < 2
                or not trajectory.is_floating_point() or trajectory.numel() == 0
                or not bool(torch.isfinite(trajectory).all())):
            raise ValueError("invalid native trajectory")
        step = _int(policy.step, "read step", 0, trajectory.shape[0]-1)
        return trajectory[step].detach().clone()
    tr = _array(trajectory, "trajectory")
    if tr.ndim < 2:
        raise ValueError("trajectory must have iteration and population axes")
    step = _int(policy.step, "read step", 0, tr.shape[0]-1)
    return tr[step].copy()


def symmetry_diagnostic(matrix) -> dict:
    """Decompose equal-shape S/A; shares are Frobenius energy, not recall.

    Skew A satisfies v.T@A@v=0 for real v, but this alone does not constrain
    the nonlinear native recurrence or its finite-time amplification.
    """
    w = _array(matrix, "matrix", ndim=2)
    if w.shape[0] != w.shape[1]:
        raise ValueError("matrix must be square")
    # Half first avoids overflow when both finite terms approach the limit.
    s = .5 * w + .5 * w.T
    a = .5 * w - .5 * w.T
    # Norms evaluated on one shared scale. Reject unrepresentable result.
    scale = float(np.max(np.abs(w)))
    if scale == 0:
        return {"symmetric": s, "skew": a, "symmetric_share": None,
                "skew_share": None, "frobenius_norm": 0.0, "informative": False}
    ss = float(np.sum((s / scale)**2))
    aa = float(np.sum((a / scale)**2))
    norm = scale * math.sqrt(ss + aa)
    if not math.isfinite(norm):
        raise ValueError("matrix norm exceeds finite numerical domain")
    return {"symmetric": s, "skew": a, "symmetric_share": ss/(ss+aa),
            "skew_share": aa/(ss+aa), "frobenius_norm": norm, "informative": True}


def sequence_variant(matrix, skew_gain: float) -> np.ndarray:
    """Detached S + gain*A candidate; zero removes directed component.

    A negative gain reverses skew direction. This function never installs it.
    """
    parts = symmetry_diagnostic(matrix)
    g = _scalar(skew_gain, "skew_gain")
    with np.errstate(over="ignore", invalid="ignore"):
        return _finite_result(parts["symmetric"] + g*parts["skew"], "sequence candidate")


@dataclass(frozen=True)
class GatedTrace:
    states: np.ndarray
    modulator_states: np.ndarray
    gates: np.ndarray
    mode: str
    dt: float


def gated_retrieval(cue, recurrent, modulatory, z0, *, steps: int = 32,
                    dt: float = .2, tau_z: float = 1., gamma: float = 10.,
                    mode: Literal["cue_only", "constant", "finite", "hard", "static_hard"] = "finite") -> GatedTrace:
    """Detached coupled rate-dynamics reference inspired by Goto et al.

    The caller supplies normalized recurrent and modulatory matrices; this
    does not assume native CA3 weights obey the paper's normalization. Both
    derivatives are evaluated from the previous state (simultaneous Euler).
    ``hard`` gates depend on current z; ``static_hard`` is frozen random mask
    determined by z0; ``constant`` speed=.5; ``cue_only`` dynamics stopped in
    this *offline rate simulation* only. Not a physical tick, plasticity,
    chemistry or native write gate. No query labels or targets accepted.
    """
    x = _array(cue, "cue")
    if x.ndim < 1:
        raise ValueError("cue must have a population axis")
    n = x.shape[-1]
    j = _weights(recurrent, n, "recurrent")
    w = _weights(modulatory, n, "modulatory")
    z = _array(z0, "initial modulator")
    if z.shape != x.shape:
        raise ValueError("initial modulator must match cue")
    t = _int(steps, "steps", 0, 4096)
    dt = _scalar(dt, "dt", 0., 1.)
    tau_z = _scalar(tau_z, "tau_z", 0.)
    gamma = _scalar(gamma, "gamma", 0.)
    if dt == 0 or tau_z == 0 or dt > tau_z:
        raise ValueError("require positive dt <= 1 and <= tau_z for Euler reference")
    if mode not in ("cue_only", "constant", "finite", "hard", "static_hard"):
        raise ValueError("unknown gated retrieval mode")
    if (3 * t + 2) * x.nbytes > _MAX_TRACE_BYTES:
        raise ValueError("gated trajectory exceeds diagnostic byte budget")
    xs, zs, gs = [x.copy()], [z.copy()], []
    static = (z > 0).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(t):
            if mode == "cue_only":
                gate = np.zeros_like(x)
            elif mode == "constant":
                gate = np.full_like(x, .5)
            elif mode == "finite":
                gate = 1. / (1. + np.exp(np.clip(-gamma*z, -700, 700)))
            elif mode == "hard":
                gate = (z > 0).astype(np.float64)
            else:
                gate = static
            if mode != "cue_only":
                p = np.tanh(x)
                j_drive = _finite_result(p @ j.T, "gated recurrent input")
                z_drive = _finite_result(p @ w.T, "modulatory input")
                x_next = _finite_result(x + dt*gate*(-x + j_drive), "gated state")
                z_next = _finite_result(z + (dt/tau_z)*(-z + z_drive), "modulator state")
                x, z = x_next, z_next
            xs.append(x.copy())
            zs.append(z.copy())
            gs.append(gate.copy())
    gates = np.stack(gs) if gs else np.empty((0, *x.shape), dtype=x.dtype)
    return GatedTrace(np.stack(xs), np.stack(zs), gates, mode, dt)


def fit_association(keys, values, *, method: Literal["hebb", "delta"] = "hebb",
                    eta: float = 1., epsilon: float = 1e-12) -> np.ndarray:
    """Detached Hebb or normalized residual-delta fit on given pairs.

    Rows are examples, columns population coordinates. Output W maps k→v
    by W@k. Native w_ca3_assoc uses bipolar pairs, diagonal suppression,
    clipping; this comparison does not reproduce those update constraints.
    Using one pass, same matrix shape and same data, compare rules only.
    """
    k = _array(keys, "keys", ndim=2)
    v = _array(values, "values", ndim=2)
    if k.shape[0] != v.shape[0]:
        raise ValueError("keys and values must have same example count")
    if method not in ("hebb", "delta"):
        raise ValueError("unknown association method")
    eta = _scalar(eta, "eta", 0., 1.)
    epsilon = _scalar(epsilon, "epsilon", 0.)
    if epsilon == 0:
        raise ValueError("epsilon must be positive")
    w = np.zeros((v.shape[1], k.shape[1]), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for ki, vi in zip(k, v):
            n2 = float(ki @ ki)
            if not math.isfinite(n2) or n2 == 0.:
                raise ValueError("key norm must be positive and finite")
            change = vi if method == "hebb" else vi - w @ ki
            if method == "hebb":
                denom = n2
            else:
                denom = n2 + epsilon
            if not math.isfinite(denom):
                raise ValueError("association denominator must be finite")
            update = eta * np.outer(change, ki / denom)
            w = _finite_result(w + update, "association weights")
    return w


def _bipolar(rng, rows, width, overlap):
    if overlap == 0.:
        return rng.choice([-1., 1.], size=(rows, width))
    # Pairwise expected (signed) cosine≈overlap: all keys overlap a common
    # random base by sqrt(overlap) in expectation before finite-size noise.
    base = rng.choice([-1., 1.], size=width)
    flips = rng.random((rows, width)) < (1. - math.sqrt(overlap)) * .5
    return np.where(flips, -base, base)


def _overlap(keys):
    if len(keys) < 2:
        return None
    gram = keys @ keys.T / keys.shape[1]
    offdiag = gram[np.triu_indices(len(keys), 1)]
    return float(np.mean(np.abs(offdiag)))


def capacity_frontier(*, width: int = 64, loads: Iterable[int] = (8, 16, 32),
                      seeds: Iterable[int] = (17, 29, 53), noise: float = .2,
                      overlap: float = 0., eta: float = 1.,
                      association: Literal["hetero", "auto"] = "hetero",
                      no_match_threshold: float = .8) -> list[dict]:
    """Paired synthetic Hebb/delta frontier, one pass, equal dense W size.

    Generates independent seed-specific key/value populations, same corrupted
    cues and random unknown keys for both rules. Report bits, exact match and
    an explicit *illustrative*, not calibrated, nearest-target threshold on
    continuous output cosine for known/unknown queries. For auto association,
    the cues themselves are the target; for hetero, values are independently
    sampled. This is a linear memory benchmark, not Hopfield dynamics, native
    acceptance, or a claim that the threshold works on real language.
    """
    width = _int(width, "width", 2, 1024)
    loads = tuple(_int(p, "load", 1, 4096) for p in loads)
    seeds = tuple(_int(s, "seed", 0, 2**64-1) for s in seeds)
    if not loads or not seeds or len(set(loads)) != len(loads) or len(set(seeds)) != len(seeds):
        raise ValueError("loads and seeds must be nonempty and unique")
    if sum(loads) * width * width * len(seeds) > 250_000_000:
        raise ValueError("requested reference exceeds bounded CPU experiment budget")
    noise = _scalar(noise, "noise", 0., 1.)
    overlap = _scalar(overlap, "overlap", 0., 1.)
    eta = _scalar(eta, "eta", 0., 1.)
    threshold = _scalar(no_match_threshold, "no_match_threshold", 0., 1.)
    if association not in ("hetero", "auto"):
        raise ValueError("association must be hetero or auto")
    records = []
    nflip = int(round(noise*width))
    for p in loads:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            keys = _bipolar(rng, p, width, overlap)
            values = keys.copy() if association == "auto" else _bipolar(rng, p, width, 0.)
            corruption = np.zeros_like(keys, dtype=bool)
            for row in corruption:
                row[rng.choice(width, size=nflip, replace=False)] = True
            cues = np.where(corruption, -keys, keys)
            # Exclude exact collisions with known keys; at full keyspace,
            # unknown probes are unavailable rather than a fabricated zero.
            unknown = _bipolar(rng, p, width, 0.)
            occupied = {row.tobytes() for row in keys}
            unknown = unknown[[row.tobytes() not in occupied for row in unknown]]
            for method in ("hebb", "delta"):
                w = fit_association(keys, values, method=method, eta=eta)
                read = _finite_result(cues @ w.T, "association output")
                # In native CA3, exactly zero belongs to the nonpositive
                # class; here it is an abstention and never a correct bit.
                ok = (np.sign(read) == values)
                def confidence(output):
                    if not len(output):
                        return np.empty(0)
                    lengths = np.linalg.norm(output, axis=1)
                    u = np.divide(output, lengths[:, None], out=np.zeros_like(output),
                                  where=lengths[:, None] > 0.)
                    return np.max(u @ values.T / math.sqrt(width), axis=1)
                known_conf = confidence(read)
                unknown_conf = confidence(unknown @ w.T)
                records.append({
                    "method": method, "seed": seed, "width": width, "load": p,
                    "load_ratio": p/width, "association": association,
                    "noise_fraction": nflip/width, "requested_overlap": overlap,
                    "mean_abs_key_overlap": _overlap(keys),
                    "weight_bytes": int(w.nbytes), "bit_accuracy": float(ok.mean()),
                    "exact_match": float(ok.all(axis=1).mean()),
                    "known_count": p, "unique_key_count": len(occupied),
                    "unique_value_count": len({row.tobytes() for row in values}),
                    "unknown_count": len(unknown),
                    "no_match_threshold": threshold,
                    "known_admission": float((known_conf > threshold).mean()),
                    "unknown_false_admission": (float((unknown_conf > threshold).mean())
                                                if len(unknown_conf) else None),
                    "corrected_corrupted_bits": (float(ok[corruption].mean())
                                                 if association == "auto" and corruption.any() else None),
                    "damaged_clean_bits": (float((~ok[~corruption]).mean())
                                           if association == "auto" and (~corruption).any() else None),
                })
    return records
