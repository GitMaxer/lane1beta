"""Role-local FHRR phase/amplitude operators and a discrete spike-time codec.

Pure NumPy reference implementation; this is not a native neuron simulator.
The packed-real interface uses interleaved Re/Im components, so a 64-real
knowledge vector occupies 32 complex channels, not 64 complex channels.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _finite(a, label):
    a = np.asarray(a)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must be finite")
    return a


def _readonly(a):
    a = np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def pack_complex(z):
    """Complex channels -> interleaved real coordinates (exact copy)."""
    z = _finite(z, "z")
    if z.ndim == 0:
        raise ValueError("expected a channel axis")
    return np.stack((z.real, z.imag), axis=-1).reshape(*z.shape[:-1], 2*z.shape[-1])


def unpack_real(x):
    """Interleaved real coordinates -> complex channels, no new coordinates."""
    x = _finite(x, "x")
    if np.iscomplexobj(x) or x.ndim == 0 or x.shape[-1] % 2:
        raise ValueError("expected an even, real channel axis")
    return x[..., ::2] + 1j*x[..., 1::2]


def _permutation(p, n=None):
    p = np.asarray(p)
    if p.ndim != 1 or p.dtype.kind not in "iu" or not len(p):
        raise ValueError("permutation must be a nonempty integer vector")
    if n is not None and len(p) != n:
        raise ValueError("permutation width mismatch")
    if not np.array_equal(np.sort(p), np.arange(len(p))):
        raise ValueError("invalid permutation")
    return p.astype(np.int64, copy=False)


@dataclass(frozen=True)
class PhasePermutation:
    """Monomial complex operator y_j = gain_j exp(i phase_j) x[p_j].

    Positive nonzero gains permit inversion. Unit gain gives a unitary
    operator preserving the complete inner-product geometry. Local
    permutations and phase shifts generally do not commute.
    """
    permutation: np.ndarray
    phase: np.ndarray
    gain: np.ndarray | float = 1.0

    def __post_init__(self):
        p = _permutation(self.permutation)
        if np.iscomplexobj(self.phase) or np.iscomplexobj(self.gain):
            raise ValueError("phase and gain must be real")
        phi = _finite(self.phase, "phase").astype(np.float64)
        if phi.shape != p.shape:
            raise ValueError("phase width mismatch")
        gain = np.broadcast_to(_finite(self.gain, "gain"), p.shape).astype(np.float64)
        if np.any(gain <= 0):
            raise ValueError("gains must be strictly positive")
        object.__setattr__(self, "permutation", _readonly(p))
        object.__setattr__(self, "phase", _readonly(np.remainder(phi + np.pi, 2*np.pi)-np.pi))
        object.__setattr__(self, "gain", _readonly(gain))

    @property
    def width(self):
        return len(self.permutation)

    @classmethod
    def identity(cls, width):
        return cls(np.arange(width), np.zeros(width))

    def apply(self, z):
        z = _finite(z, "z")
        if z.ndim == 0 or z.shape[-1] != self.width:
            raise ValueError("channel width mismatch")
        return _finite(z[..., self.permutation] * self.gain * np.exp(1j*self.phase), "result")

    def apply_real(self, x):
        return pack_complex(self.apply(unpack_real(x)))

    def inverse(self):
        p = np.argsort(self.permutation)
        return PhasePermutation(p, -self.phase[p], 1/self.gain[p])

    def then(self, other):
        """Apply self first, then other; does not increase memory width."""
        if not isinstance(other, PhasePermutation) or self.width != other.width:
            raise ValueError("operator width mismatch")
        p = other.permutation
        return PhasePermutation(self.permutation[p], self.phase[p]+other.phase, self.gain[p]*other.gain)

    def event_shift(self, bins, atol=1e-10):
        """Exact integer shifts only when unit gains and phases on stated grid."""
        bins = _check_bins(bins)
        if np.any(self.gain != 1):
            raise ValueError("gain is not unit; cannot transform timing-only events")
        step = 2*np.pi/bins
        turns = self.phase/step
        rounded = np.rint(turns)
        if not np.allclose(turns, rounded, atol=atol, rtol=0):
            raise ValueError("phase is not on the stated timing grid")
        return rounded.astype(np.int64) % bins

    def apply_events(self, events):
        return events.shift_permute(self.permutation, self.event_shift(events.bins))

    def compile(self, bins=None):
        """Cache the geometric multiplier and optional discrete timing-grid shift."""
        return CompiledPhase(self, bins)


@dataclass(frozen=True)
class CompiledPhase:
    """Precomputed monomial coefficients, optionally exact timing-grid shifts."""
    operator: PhasePermutation
    bins: int | None = None

    def __post_init__(self):
        if not isinstance(self.operator, PhasePermutation):
            raise TypeError("PhasePermutation required")
        op = self.operator
        object.__setattr__(self, "multiplier", _readonly(op.gain*np.exp(1j*op.phase)))
        object.__setattr__(self, "inverse_permutation", _readonly(np.argsort(op.permutation)))
        if self.bins is not None:
            object.__setattr__(self, "bins", _check_bins(self.bins))
            object.__setattr__(self, "grid_shifts", _readonly(op.event_shift(self.bins)))
        else:
            object.__setattr__(self, "grid_shifts", None)

    @property
    def additional_bytes(self):
        return self.multiplier.nbytes+self.inverse_permutation.nbytes+(0 if self.grid_shifts is None else self.grid_shifts.nbytes)

    def apply(self,z):
        z=_finite(z,"z")
        if z.ndim == 0 or z.shape[-1]!=self.operator.width:
            raise ValueError("channel width mismatch")
        return _finite(z[...,self.operator.permutation]*self.multiplier,"result")

    def apply_real(self,x):
        return pack_complex(self.apply(unpack_real(x)))

    def apply_events(self,events):
        if not isinstance(events,SpikeEvents) or events.bins!=self.bins or events.shape[-1]!=self.operator.width:
            raise ValueError("events do not match compiled grid")
        n=self.operator.width
        iout=self.inverse_permutation[events.indices%n]
        tx=(events.time_bins+self.grid_shifts[iout])%events.bins
        return SpikeEvents(events.shape,events.bins,events.indices//n*n+iout,tx,
                           events.amplitude_bits,events.amplitude_codes,events.max_amplitude)


def fit_phase_permutation(x, y, permutation, fit_gain=False):
    """Least-squares diagonal complex fit after known permutation.

    All observations are supplied by the caller. No labels or expected answers
    are accessed at evaluation. Unsupported source/output coordinates fail
    closed rather than invent a phase. Nonunit gain is not geometry-preserving.
    """
    x = _finite(x, "x")
    y = _finite(y, "y")
    if x.ndim < 2 or x.shape != y.shape or x.shape[-1] == 0:
        raise ValueError("x and y require aligned observations and channels")
    p = _permutation(permutation, x.shape[-1])
    xx = x[..., p].reshape(-1, p.size)
    yy = y.reshape(-1, p.size)
    denom = np.sum(abs(xx)**2, axis=0)
    cross = np.sum(np.conj(xx)*yy, axis=0)
    if np.any(denom <= 1e-15) or np.any(abs(cross) <= 1e-15):
        raise ValueError("unsupported operator coordinate")
    gain = abs(cross)/denom if fit_gain else 1.0
    return PhasePermutation(p, np.angle(cross), gain)


def _check_bins(bins):
    if not isinstance(bins, (int, np.integer)) or not 2 <= bins <= 2**31 - 1:
        raise ValueError("integer bins in [2, 2**31-1] required")
    return int(bins)


@dataclass(frozen=True)
class SpikeEvents:
    """Sparse event records: one event per active channel per cycle.

    Index is a flat index into logical (..., channels) shape. Time bins carry
    phase. Optional amplitude code is an *additional* payload, not a phase-only
    neuronal implementation. Silence is represented by absence of an event.
    """
    shape: tuple[int, ...]
    bins: int
    indices: np.ndarray
    time_bins: np.ndarray
    amplitude_bits: int = 0
    amplitude_codes: np.ndarray | None = None
    max_amplitude: float = 1.0

    def __post_init__(self):
        shape = tuple(self.shape)
        if not shape or any(not isinstance(s, (int, np.integer)) or s < 1 for s in shape):
            raise ValueError("positive logical shape required")
        bins = _check_bins(self.bins)
        if not isinstance(self.amplitude_bits, (int, np.integer)) or not 0 <= self.amplitude_bits <= 16:
            raise ValueError("amplitude_bits must be integer [0,16]")
        if not np.isfinite(self.max_amplitude) or self.max_amplitude <= 0:
            raise ValueError("max_amplitude must be finite and positive")
        ix = np.asarray(self.indices)
        t = np.asarray(self.time_bins)
        if ix.ndim != 1 or t.shape != ix.shape or ix.dtype.kind not in "iu" or t.dtype.kind not in "iu":
            raise ValueError("aligned integer event vectors required")
        if np.any(ix < 0) or np.any(ix >= np.prod(shape)) or len(np.unique(ix)) != len(ix):
            raise ValueError("event index out of bounds or duplicated")
        if np.any(t < 0) or np.any(t >= bins):
            raise ValueError("timing outside cycle")
        order = np.argsort(ix, kind="stable")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "bins", bins)
        object.__setattr__(self, "indices", _readonly(ix[order].astype(np.int64)))
        object.__setattr__(self, "time_bins", _readonly(t[order].astype(np.int64)))
        if self.amplitude_bits:
            codes = np.asarray(self.amplitude_codes)
            if codes.dtype.kind not in "iu" or codes.shape != ix.shape:
                raise ValueError("amplitude codes must align to events")
            if np.any(codes < 1) or np.any(codes >= 2**self.amplitude_bits):
                raise ValueError("active amplitude code outside allowed range")
            object.__setattr__(self, "amplitude_codes", _readonly(codes[order].astype(np.uint16)))
        elif self.amplitude_codes is not None:
            raise ValueError("phase-only events cannot include amplitude codes")

    @property
    def count(self):
        return len(self.indices)

    @property
    def ideal_payload_bits(self):
        # excludes actual Python container/header; shape/clock transmitted once
        index_bits = max(1, (int(np.prod(self.shape))-1).bit_length())
        time_bits = (self.bins-1).bit_length()
        return self.count*(index_bits+time_bits+self.amplitude_bits)

    @property
    def payload_nbytes(self):
        return self.indices.nbytes+self.time_bins.nbytes+(0 if self.amplitude_codes is None else self.amplitude_codes.nbytes)

    def shift_permute(self, permutation, shift_bins):
        """Discrete event-domain monomial operator; exact modular shift."""
        n = self.shape[-1]
        p = _permutation(permutation, n)
        shifts = np.asarray(shift_bins)
        if shifts.shape != p.shape or shifts.dtype.kind not in "iu":
            raise ValueError("integer grid shifts of matching width required")
        iout = np.argsort(p)[self.indices % n]
        out_indices = self.indices // n*n + iout
        out_t = (self.time_bins + shifts[iout] % self.bins) % self.bins
        return SpikeEvents(
            self.shape, self.bins, out_indices, out_t, self.amplitude_bits,
            self.amplitude_codes, self.max_amplitude)


def encode_events(z, bins=32, amplitude_bits=0, max_amplitude=1.0):
    """Round phase to the nearest timing bin; amplitudes quantize if requested.

    Phase-only decoding maps every nonzero modulus to one (lossy for
    non-unitary vectors). Finite amplitude codes may map small inputs to silence.
    """
    bins = _check_bins(bins)
    z = _finite(z, "z")
    if not z.ndim or any(s < 1 for s in z.shape):
        raise ValueError("nonempty channel shape required")
    if not isinstance(amplitude_bits, (int, np.integer)) or not 0 <= amplitude_bits <= 16:
        raise ValueError("amplitude_bits must be integer [0,16]")
    if not np.isfinite(max_amplitude) or max_amplitude <= 0:
        raise ValueError("max_amplitude must be finite and positive")
    flat = z.reshape(-1)
    amp = abs(flat)
    codes = None
    if amplitude_bits:
        if np.any(amp > max_amplitude*(1+1e-12)):
            raise ValueError("amplitude exceeds declared calibration cap")
        codes = np.rint(amp/max_amplitude*(2**amplitude_bits-1)).astype(np.uint16)
        keep = np.flatnonzero(codes)
        codes = codes[keep]
    else:
        keep = np.flatnonzero(amp > 0)
    t = np.rint(np.angle(flat[keep])*bins/(2*np.pi)).astype(np.int64) % bins
    return SpikeEvents(z.shape, bins, keep, t, amplitude_bits, codes, max_amplitude)


def decode_events(events):
    if not isinstance(events, SpikeEvents):
        raise TypeError("expected SpikeEvents")
    amp = 1.0
    if events.amplitude_bits:
        amp = events.amplitude_codes.astype(np.float64)*events.max_amplitude/(2**events.amplitude_bits-1)
    out = np.zeros(int(np.prod(events.shape)), dtype=np.complex128)
    out[events.indices] = amp*np.exp(2j*np.pi*events.time_bins/events.bins)
    return out.reshape(events.shape)
