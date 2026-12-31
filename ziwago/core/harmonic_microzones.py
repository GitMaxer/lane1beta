"""HMT-64: opt-in, block-local harmonic transport of canonical VSA addresses.

Each of eight 256-bin SDR modules owns four orthonormal Fourier pairs (8D).
A uniform cyclic address shift in a module is exactly a rotation in its four
planes, NOT a translation in the connectome or a change to any other module.
This is a lossy sketch, not a token identity, and is not the legacy w_proj.
No live Flat state, weights, clock, RNG, chemistry or defaults are modified.
"""
from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np

MODULES = 8
BINS = 256
ACTIVE = 5
WIDTH = 8
FREQUENCIES = (1, 16, 47, 90)
GEOMETRY_ID = "hmt64-sdr256-k5-f1-16-47-90-v1"

# One shared orthonormal (non-DC, non-Nyquist) basis. Immutable by convention.
_angles = (2 * np.pi / BINS) * (
    np.arange(BINS, dtype=np.int64)[:, None] * np.asarray(FREQUENCIES)[None, :]
    % BINS
)
_PHASE = np.stack((np.cos(_angles), np.sin(_angles)), axis=-1)
del _angles
_PHASE.setflags(write=False)
_BASIS = (_PHASE * np.sqrt(2.0 / BINS)).reshape(BINS, WIDTH)
_BASIS.setflags(write=False)


def _canonical_bins(value):
    rows = np.asarray(value)
    if rows.ndim < 2 or rows.shape[-2:] != (MODULES, ACTIVE):
        raise ValueError("expected [...,8,5] canonical VSA bin addresses")
    if rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= BINS):
        raise ValueError("bin addresses must be integers in [0,256)")
    rows = np.sort(rows.astype(np.uint8, copy=False), axis=-1)
    if np.any(rows[..., 1:] == rows[..., :-1]):
        raise ValueError("duplicate addresses are not a canonical five-active SDR")
    return rows


def _shift_vector(shifts):
    shifts = np.asarray(shifts)
    if shifts.shape != (MODULES,) or shifts.dtype.kind not in "iu":
        raise ValueError("expected eight integer cyclic shifts")
    return np.remainder(shifts, BINS).astype(np.int64)


def _vectors(value):
    x = np.asarray(value)
    if x.ndim < 2 or x.shape[-2:] != (MODULES, WIDTH):
        raise ValueError("expected [...,8,8] harmonic coordinates")
    if x.dtype not in (np.dtype("float32"), np.dtype("float64")) or not np.isfinite(x).all():
        raise ValueError("harmonic coordinates must be finite float32 or float64")
    return x


def encode(bins, *, dtype=np.float64):
    """Sparse projection: [...,8,5] -> [...,8,8], no 2048D dense SDR.

    Sorting is intentional: row order is not part of binary SDR identity.
    Every module is reduced independently; intermediate allocations are bounded.
    """
    dt = np.dtype(dtype)
    if dt not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("output must be float32 or float64")
    rows = _canonical_bins(bins)
    flat = rows.reshape(-1, MODULES, ACTIVE)
    result = np.empty((len(flat), MODULES, WIDTH), dtype=dt)
    for start in range(0, len(flat), 1024):
        result[start:start + 1024] = _BASIS[flat[start:start + 1024]].sum(axis=-2)
    return result.reshape(rows.shape[:-1] + (WIDTH,))


def shift_bins(bins, shifts):
    """Reference group action on the actual sparse SDR set."""
    return np.sort((_canonical_bins(bins).astype(np.int64) +
                    _shift_vector(shifts)[:, None]) % BINS, axis=-1).astype(np.uint8)


def rotate(value, shifts):
    """Apply the same cyclic action directly on coordinates, O(64) per item.

    Identity blocks are copied bit-for-bit (including signed zero).
    The input is never mutated. Float32 is rounded only at output.
    No global normalization: it would couple unrelated modules.
    """
    x = _vectors(value)
    s = _shift_vector(shifts)
    out = x.copy()
    for module in np.flatnonzero(s):
        pairs = x[..., module, :].astype(np.float64, copy=False).reshape(
            x.shape[:-2] + (WIDTH // 2, 2))
        c, t = _PHASE[s[module], :, 0], _PHASE[s[module], :, 1]
        a, b = pairs[..., 0], pairs[..., 1]
        with np.errstate(over="ignore", invalid="ignore"):
            transformed = np.stack((a * c - b * t, a * t + b * c), axis=-1)
            out[..., module, :] = transformed.reshape(x.shape[:-2] + (WIDTH,))
    if not np.isfinite(out).all():
        raise ValueError("rotation overflowed the output precision")
    return out


def unrotate(value, shifts):
    return rotate(value, (-_shift_vector(shifts)) % BINS)


def overlap_bounds(query, rows):
    """Per-module bounds for exact binary SDR overlap (same canonical K=5).

    For x,y with known DC mass K^2/N and orthonormal projection P:
      <x,y> = <Px,Py> + K^2/N + <rx,ry>,
      |<rx,ry>| <= ||rx|| ||ry||.
    Bounds concern sparse address overlap, never semantic/token identity.
    Use float64 coordinates produced by encode/rotate, not arbitrary scaled
    native embeddings. Loose intervals are expected for 8 of 256 dimensions.
    """
    q, r = _vectors(query), _vectors(rows)
    if q.dtype != np.float64 or r.dtype != np.float64:
        raise ValueError("certification requires float64 harmonic coordinates")
    dc = ACTIVE ** 2 / BINS
    available = ACTIVE - dc
    with np.errstate(over="ignore", invalid="ignore"):
        qnorm = np.sum(q * q, axis=-1)
        rnorm = np.sum(r * r, axis=-1)
    # Numeric allowance for f64 projection/phase roundoff. Reject unsupported
    # scale rather than pretending an arbitrary embedding represents binary K.
    tol = 1e-10
    if np.any(qnorm > available + tol) or np.any(rnorm > available + tol):
        raise ValueError("coordinates exceed canonical SDR energy")
    center = np.sum(q * r, axis=-1) + dc
    radius = np.sqrt(np.maximum(0.0, available - qnorm + tol) *
                     np.maximum(0.0, available - rnorm + tol))
    lo = np.clip(np.ceil(center - radius - tol), 0, ACTIVE).astype(np.int64)
    hi = np.clip(np.floor(center + radius + tol), 0, ACTIVE).astype(np.int64)
    if np.any(lo > hi):
        raise ValueError("coordinates have no compatible integer overlap")
    return lo, hi


def sparse_overlap(query_bins, candidate_bins):
    """Authoritative per-module set intersection, including projected aliases."""
    query, candidate = _canonical_bins(query_bins), _canonical_bins(candidate_bins)
    return np.sum(query[..., :, :, None] == candidate[..., :, None, :],
                  axis=(-1, -2), dtype=np.int64)


@dataclass(frozen=True)
class NativeMicrozoneTable:
    """Explicit experimental bridge; retain source addresses for verification."""
    token_ids: tuple[int, ...]
    bins: np.ndarray
    coordinates: np.ndarray
    geometry: str = GEOMETRY_ID

    @property
    def flat(self):
        return self.coordinates.reshape(len(self.token_ids), MODULES * WIDTH)


def compile_native_tokens(encoder, token_ids, *, dtype=np.float32):
    """Read native canonical bin sets, without rewriting the encoder or cache.

    Caller must hold a paused/exclusive encoder. This is intentionally opt-in
    and cannot be fed to existing learned 64D router/readout weights as an
    equivalent replacement. The source token IDs and sets remain explicit;
    unresolved legacy tokens retain their actual (possibly aliased) addresses.
    """
    expected = (MODULES, BINS, ACTIVE, MODULES * WIDTH)
    actual = tuple(getattr(encoder, field, None) for field in
                   ("n_modules", "bins_per_module", "active_per_module", "d_out"))
    if actual != expected:
        raise ValueError("bridge requires native 8x256 SDR, 5 active/module, 64D")
    ids = []
    rows = []
    for token_id in token_ids:
        if isinstance(token_id, (bool, np.bool_)):
            raise ValueError("token identity must be a nonnegative integer")
        try:
            tid = index(token_id)
        except TypeError as exc:
            raise ValueError("token identity must be a nonnegative integer") from exc
        if tid < 0:
            raise ValueError("token identity must be a nonnegative integer")
        # Native _token_bins uses learn=False for compositional hashed leaves.
        source = encoder._token_bins(tid)
        if hasattr(source, "detach"):
            source = source.detach().cpu().numpy()
        row = _canonical_bins(source)
        if row.shape != (MODULES, ACTIVE):
            raise ValueError("native encoder returned a noncanonical row")
        rows.append(row)
        ids.append(tid)
    packed = np.stack(rows) if rows else np.empty((0, MODULES, ACTIVE), dtype=np.uint8)
    coords = encode(packed, dtype=dtype)
    packed.setflags(write=False)
    coords.setflags(write=False)
    return NativeMicrozoneTable(tuple(ids), packed, coords)


@dataclass(frozen=True)
class PairBatch:
    """Paired measured SDR addresses; observed=False is not zero activity.

    IDs identify source observations. The caller must guarantee genuine,
    independently acquired fit/validation provenance; labels alone cannot.
    """
    ids: tuple[str, ...]
    before: np.ndarray
    after: np.ndarray
    observed: np.ndarray


@dataclass(frozen=True)
class ModuleEvidence:
    shift: int | None
    status: str
    fit_pairs: int
    validation_pairs: int
    fit_margin: int | None = None
    validation_margin: int | None = None


@dataclass(frozen=True)
class QualifiedTransport:
    modules: tuple[ModuleEvidence, ...]
    min_overlap: int
    min_pairs: int
    geometry: str = GEOMETRY_ID

    def apply(self, value, *, modules):
        """Apply only explicitly requested, independently qualified blocks."""
        selected = tuple(modules)
        if not selected or any(type(m) is not int or not 0 <= m < MODULES for m in selected):
            raise ValueError("select at least one valid integer module")
        if len(set(selected)) != len(selected):
            raise ValueError("duplicate module request")
        shifts = np.zeros(MODULES, dtype=np.int64)
        for m in selected:
            evidence = self.modules[m]
            if evidence.status != "qualified" or evidence.shift is None:
                raise ValueError(f"module {m} has no qualified transport")
            shifts[m] = evidence.shift
        return rotate(value, shifts)


def _pairs(batch):
    if not isinstance(batch, PairBatch):
        raise ValueError("expected PairBatch evidence")
    a, b = np.asarray(batch.before), np.asarray(batch.after)
    observed = np.asarray(batch.observed)
    if isinstance(batch.ids, str):
        raise ValueError("observation IDs must be a sequence")
    ids = tuple(batch.ids)
    if (a.ndim != 3 or a.shape[-2:] != (MODULES, ACTIVE) or a.shape != b.shape
            or a.dtype.kind not in "iu" or b.dtype.kind not in "iu"
            or observed.shape != a.shape[:2] or observed.dtype != np.bool_
            or len(ids) != len(a)):
        raise ValueError("invalid paired observation shapes or mask")
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("observation IDs must be unique nonempty strings")
    # Missing entries may carry -1 or other integer placeholders. Never
    # interpret them as sparse observations; normalize only the masked slots.
    dummy = np.arange(ACTIVE, dtype=np.uint8)
    a = _canonical_bins(np.where(observed[..., None], a, dummy))
    b = _canonical_bins(np.where(observed[..., None], b, dummy))
    return ids, a, b, observed


def _histograms(before, after):
    """Exact sparse cross-correlation: 25 differences instead of 256x256."""
    diffs = (after.astype(np.int16)[:, :, None] -
             before.astype(np.int16)[:, None, :]) % BINS
    hist = np.zeros((len(before), BINS), dtype=np.uint8)
    np.add.at(hist, (np.arange(len(before))[:, None], diffs.reshape(-1, ACTIVE ** 2)), 1)
    return hist


def _candidate(hist, min_overlap):
    votes = hist.sum(axis=0, dtype=np.int64)
    winner = int(votes.argmax())
    best = int(votes[winner])
    votes[winner] = -1
    margin = best - int(votes.max())
    if margin <= 0:
        return None, margin, "ambiguous"
    if np.any(hist[:, winner] < min_overlap):
        return None, margin, "inconsistent"
    return winner, margin, "supported"


def calibrate_transport(fit, validation, *, min_pairs=2, min_overlap=ACTIVE):
    """Learn a discrete local phase law from fit pairs; qualify on held pairs.

    Fit and validation each need an independently unique, supported shift.
    No winner -> no action. No unobserved module is treated as an identity.
    One changed active address can be tolerated only by explicitly opting into
    min_overlap=4; then evidence is approximate, not proof of exact transport.
    """
    if type(min_pairs) is not int or min_pairs < 2:
        raise ValueError("at least two fit and two validation observations required")
    if type(min_overlap) is not int or not ACTIVE - 1 <= min_overlap <= ACTIVE:
        raise ValueError("minimum sparse overlap must be four or five")
    fi, a, b, mask = _pairs(fit)
    vi, c, d, valmask = _pairs(validation)
    if set(fi).intersection(vi):
        raise ValueError("fit and validation observation IDs overlap")
    result = []
    for m in range(MODULES):
        n = int(mask[:, m].sum())
        k = int(valmask[:, m].sum())
        if n < min_pairs:
            result.append(ModuleEvidence(None, "insufficient_fit", n, k))
            continue
        win, margin, status = _candidate(_histograms(a[mask[:, m], m], b[mask[:, m], m]), min_overlap)
        if win is None:
            result.append(ModuleEvidence(None, status + "_fit", n, k, margin))
            continue
        if k < min_pairs:
            result.append(ModuleEvidence(None, "insufficient_validation", n, k, margin))
            continue
        held, vm, _ = _candidate(_histograms(c[valmask[:, m], m], d[valmask[:, m], m]), min_overlap)
        if held != win:
            result.append(ModuleEvidence(None, "heldout_disagreement", n, k, margin, vm))
            continue
        result.append(ModuleEvidence(win, "qualified", n, k, margin, vm))
    return QualifiedTransport(tuple(result), min_overlap, min_pairs)


@dataclass(frozen=True)
class HarmonicTrace:
    """A recurrent field, not a binary SDR and not a native spike receipt."""
    tick: int
    coordinates: np.ndarray
    geometry: str = GEOMETRY_ID


@dataclass(frozen=True)
class TraceReceipt:
    elapsed_ticks: int
    observed: tuple[bool, ...]
    elapsed_retention: tuple[float, ...]
    injection: tuple[float, ...]
    transported_modules: tuple[int, ...]


def initial_trace(tick=0):
    if type(tick) is not int or tick < 0:
        raise ValueError("trace tick must be a nonnegative integer")
    value = np.zeros((MODULES, WIDTH), dtype=np.float64)
    value.setflags(write=False)
    return HarmonicTrace(tick, value)


def _gain(value, name):
    v = np.asarray(value)
    if (v.shape != (MODULES,) or v.dtype.kind not in "iuf"
            or not np.isfinite(v).all() or np.any((v < 0) | (v > 1))):
        raise ValueError(f"{name} must be eight finite gains in [0,1]")
    return v.astype(np.float64)


def advance_trace(previous, tick, *, source, observed, retention, injection,
                  law=None, modules=()):
    """Pure event-clock recurrence with independent block energy envelopes.

    Each block: h' = (1-g) * rho**dt * T(h) + g * source. T is a qualified
    rotation, or identity. Missing source: g=0 (no invented observation).
    Observed zero with g>0 is distinct from missing data. Gains are explicitly
    supplied by a caller; binding them to actual chemistry and event clocks
    is a future native intervention, not asserted here. No target is used.
    """
    if (not isinstance(previous, HarmonicTrace) or previous.geometry != GEOMETRY_ID
            or type(previous.tick) is not int or previous.tick < 0
            or type(tick) is not int or not previous.tick < tick
            or tick - previous.tick > 2**53):
        raise ValueError("trace requires a matching owner geometry and increasing clock")
    old = _vectors(previous.coordinates)
    if old.shape != (MODULES, WIDTH):
        raise ValueError("expected one recurrent field")
    source = np.asarray(source)
    mask = np.asarray(observed)
    if (source.shape != old.shape or source.dtype not in (np.float32, np.float64)
            or mask.shape != (MODULES,) or mask.dtype != np.bool_
            or not np.isfinite(source[mask]).all()):
        raise ValueError("invalid observed source or mask")
    rho, inject = _gain(retention, "retention"), _gain(injection, "injection")
    if np.any(inject[~mask] != 0):
        raise ValueError("missing observations cannot inject into the trace")
    selected = tuple(modules)
    if selected:
        if not isinstance(law, QualifiedTransport) or law.geometry != GEOMETRY_ID:
            raise ValueError("explicit transport requires matching qualified law")
        old = law.apply(old, modules=selected)
    elif law is not None:
        raise ValueError("law supplied without explicitly selected modules")
    dt = tick - previous.tick
    decay = rho ** dt
    # Masked coordinates may be unknown (including NaN); never multiply an
    # unknown by zero. The state transition returns a fresh owned array.
    out = old.astype(np.float64) * (decay * (1 - inject))[:, None]
    out[mask] += source[mask].astype(np.float64) * inject[mask, None]
    if not np.isfinite(out).all():
        raise ValueError("trace update overflowed")
    out.setflags(write=False)
    return (HarmonicTrace(tick, out),
            TraceReceipt(dt, tuple(map(bool, mask)), tuple(map(float, decay)),
                         tuple(map(float, inject)), selected))
