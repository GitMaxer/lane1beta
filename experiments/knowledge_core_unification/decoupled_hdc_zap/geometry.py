"""Opt-in decoupled role geometry and bounded sparse TensorSketch composition.

Knowledge h is an immutable tuple of separate harmonic fields; activation g is
never part of h, its identity, or its role algebra. Only transient composition
consults g. A fixed layout of direct and pair blocks gives comparable memory
addresses across activation patterns. Inactive blocks are not computed.

This is an experimental geometric operator, not a native HKB or learned VSA
replacement. HMT projections remain lossy; retain original SDR/token evidence
where exact identity is required. TensorSketch is approximate and is not an
invertible replacement for canonical knowledge fields.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from operator import index
from typing import ClassVar

import numpy as np

from ziwago.core import harmonic_microzones as hmt

ROLES = ("object", "relation", "context")
PAIRS = ((0, 1), (0, 2), (1, 2))
# A balanced schedule: whole Fourier planes, every module represented at 16D,
# all four frequencies represented in each eight-plane layer. Each role has
# its own independent source HMT, even when two roles select the same planes.
PLANE_ORDER = tuple(m * 4 + (m + layer) % 4 for layer in range(4) for m in range(8))


def _index(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _role_index(role):
    if isinstance(role, str):
        if role not in ROLES:
            raise ValueError(f"unknown role: {role}")
        return ROLES.index(role)
    i = _index(role, "role")
    if not 0 <= i < len(ROLES):
        raise ValueError("role out of range")
    return i


def _float_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("geometry precision must be float32 or float64")
    return dtype


def _immutable(a, dtype=None):
    """Use bytes-backed arrays: callers cannot re-enable their write flag."""
    a = np.ascontiguousarray(a, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _finite_array(value, shape=None, *, dtype=None):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or (shape is not None and a.shape != shape):
        raise ValueError("invalid geometry array shape or dtype")
    if dtype is not None:
        a = a.astype(dtype, copy=False)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite geometry")
    return a


def _hmt_flat(value):
    a = _finite_array(value)
    if a.shape[-2:] == (hmt.MODULES, hmt.WIDTH):
        return a.reshape(a.shape[:-2] + (64,))
    if a.ndim >= 1 and a.shape[-1] == 64:
        return a
    raise ValueError("expected [...,8,8] or [...,64] source harmonic coordinates")


@dataclass(frozen=True)
class Layout:
    """64 real coordinates divided into contiguous, complete Fourier planes."""
    widths: tuple[int, int, int] = (24, 24, 16)
    names: ClassVar[tuple[str, ...]] = ROLES

    def __post_init__(self):
        widths = tuple(_index(w, "field width") for w in self.widths)
        if len(widths) != 3 or sum(widths) != 64 or any(w <= 0 or w % 2 for w in widths):
            raise ValueError("three positive even field widths must sum to 64")
        object.__setattr__(self, "widths", widths)

    @property
    def total(self):
        return sum(self.widths)

    @property
    def slices(self):
        a, b, c = self.widths
        return (slice(0, a), slice(a, a+b), slice(a+b, a+b+c))

    def split(self, vector):
        vector = _finite_array(vector)
        if vector.ndim == 0 or vector.shape[-1] != self.total:
            raise ValueError("expected final axis of layout width")
        return tuple(vector[..., s] for s in self.slices)

    def planes(self, role):
        return PLANE_ORDER[:self.widths[_role_index(role)] // 2]

    def select_hmt(self, value, role):
        planes = self.planes(role)
        indices = tuple(i for p in planes for i in (2*p, 2*p+1))
        return _hmt_flat(value)[..., indices]


@dataclass(frozen=True, eq=False)
class Knowledge:
    """Immutable canonical h, with no route, weight, context gate or page state."""
    layout: Layout
    fields: tuple[np.ndarray, np.ndarray, np.ndarray]

    def __post_init__(self):
        if not isinstance(self.layout, Layout) or len(self.fields) != 3:
            raise ValueError("expected Layout and three independent arrays")
        # Preserve native f32/f64. A mixed input is explicitly promoted once.
        arrays = tuple(_finite_array(x, (w,)) for x, w in zip(self.fields, self.layout.widths))
        dtype = np.result_type(*(a.dtype for a in arrays), np.float32)
        dtype = np.float32 if dtype.itemsize <= 4 else np.float64
        object.__setattr__(self, "fields", tuple(_immutable(x, dtype) for x in arrays))

    @classmethod
    def from_vector(cls, vector, layout=Layout()):
        return cls(layout, layout.split(vector))

    @classmethod
    def from_hmt(cls, obj, relation, context, *, layout=Layout(), dtype=np.float32):
        """Materialize separate compact role fields from independent source HMTs."""
        dtype = _float_dtype(dtype)
        return cls(layout, tuple(layout.select_hmt(v, i).astype(dtype, copy=False)
                                 for i, v in enumerate((obj, relation, context))))

    @property
    def vector(self):
        """Explicit transport view, not a replacement for the three fields."""
        return _immutable(np.concatenate(self.fields))

    @property
    def nbytes(self):
        return sum(f.nbytes for f in self.fields)

    @property
    def identity(self):
        """Exact identity of this representation (not source token identity)."""
        digest = hashlib.sha256(b"decoupled-hmt-fields-v1")
        digest.update(bytes(self.layout.widths))
        digest.update(self.fields[0].dtype.str.encode("ascii"))
        for f in self.fields:
            digest.update(f.tobytes())
        return digest.hexdigest()

    def __eq__(self, other):
        return isinstance(other, Knowledge) and self.identity == other.identity

    def __hash__(self):
        return hash(self.identity)

    def field(self, role):
        return self.fields[_role_index(role)]

    def with_field(self, role, value):
        role = _role_index(role)
        fields = list(self.fields)
        # Do not let a single-field update silently promote all other fields.
        fields[role] = _finite_array(value, (self.layout.widths[role],), dtype=fields[role].dtype)
        return Knowledge(self.layout, tuple(fields))

    def rotate(self, role, shifts):
        """HMT group action on selected source Fourier planes, one role only.

        ``shifts`` is a scalar integer (all modules), or eight module shifts.
        The operation is orthogonal and reversible to field precision.
        Exact source-equivariance holds for fields made by ``from_hmt``.
        """
        i = _role_index(role)
        s = np.asarray(shifts)
        if s.ndim == 0:
            s = np.full(hmt.MODULES, _index(s.item(), "shift") % hmt.BINS, dtype=np.int64)
        if s.shape != (hmt.MODULES,) or s.dtype.kind not in "iu":
            raise ValueError("expected integer module shifts")
        s = np.remainder(s, hmt.BINS).astype(np.int64)
        x = self.fields[i].reshape(-1, 2)
        out = x.copy()
        for j, plane in enumerate(self.layout.planes(i)):
            shift = int(s[plane // 4])
            if not shift:
                continue
            theta = (2*np.pi/hmt.BINS) * ((shift*hmt.FREQUENCIES[plane % 4]) % hmt.BINS)
            c, t = np.cos(theta), np.sin(theta)
            a, b = map(float, x[j])
            out[j] = a*c-b*t, a*t+b*c
        return self.with_field(i, out.ravel())

    def unrotate(self, role, shifts):
        s = np.asarray(shifts)
        if s.ndim == 0:
            return self.rotate(role, -_index(s.item(), "shift") % hmt.BINS)
        if s.shape != (hmt.MODULES,) or s.dtype.kind not in "iu":
            raise ValueError("expected integer module shifts")
        return self.rotate(role, (-np.remainder(s, hmt.BINS).astype(np.int64)) % hmt.BINS)

    def bind(self, role, key_perm):
        """Exact VSA role permutation on complete planes (pure block operation).

        This is a reversible role permutation, not a claim that permuting
        native planes is a physical address translation. Undo it before
        interpreting the field as source HMT coordinates.
        """
        i = _role_index(role)
        p = _permutation(key_perm, self.layout.widths[i] // 2)
        return self.with_field(i, self.fields[i].reshape(-1, 2)[p].ravel())

    def unbind(self, role, key_perm):
        i = _role_index(role)
        p = _permutation(key_perm, self.layout.widths[i] // 2)
        return self.bind(i, np.argsort(p))


def _permutation(value, n):
    p = tuple(_index(v, "permutation index") for v in value)
    if len(p) != n or set(p) != set(range(n)):
        raise ValueError("invalid Fourier-plane permutation")
    return np.asarray(p, dtype=np.intp)


class TensorSketch:
    """Seeded ordered-pair CountSketch convolution, no full outer product.

    FFT convolution is algebraically equal to explicit hashing of the outer
    product; the resulting width-limited sketch only approximates its kernel.
    Raw output is float64 for an auditable numerical reference.
    """
    def __init__(self, widths, dimension, seed=0):
        widths = tuple(_index(w, "field width") for w in widths)
        self.dimension = _index(dimension, "sketch dimension")
        if len(widths) != 2 or any(w <= 0 for w in widths) or self.dimension <= 0:
            raise ValueError("positive pair widths and dimension required")
        self.widths = widths
        self.seed = _index(seed, "seed")
        rng = np.random.default_rng(self.seed)
        self.hashes = tuple(_immutable(rng.integers(0, self.dimension, w, dtype=np.int32)) for w in widths)
        self.signs = tuple(_immutable(rng.choice(np.array([-1, 1], np.int8), w)) for w in widths)

    @property
    def parameter_nbytes(self):
        return sum(x.nbytes for x in self.hashes+self.signs)

    def count_sketch(self, value, field):
        field = _index(field, "pair role")
        if not 0 <= field < 2:
            raise ValueError("pair role must be 0 or 1")
        a = _finite_array(value, dtype=np.float64)
        if a.ndim == 0 or a.shape[-1] != self.widths[field]:
            raise ValueError("incorrect CountSketch field width")
        hashes, signs = self.hashes[field], self.signs[field]
        if a.ndim == 1:
            # Native single-key path: no per-coordinate Python dispatch.
            return np.bincount(hashes, weights=a*signs, minlength=self.dimension)
        out = np.zeros(a.shape[:-1]+(self.dimension,), dtype=np.float64)
        if np.prod(a.shape[:-1], dtype=np.int64) <= 128:
            # Duplicate-index safe C-level scatter for small batches.
            np.add.at(np.moveaxis(out,-1,0), hashes, np.moveaxis(a*signs,-1,0))
        else:
            # For large batches, vectorized column accumulations have lower
            # scatter overhead (same algebra, no term-pair materialization).
            for i, (h, sign) in enumerate(zip(hashes, signs)):
                out[..., h] += sign*a[..., i]
        return out

    def sketch(self, a, b):
        a, b = self.count_sketch(a, 0), self.count_sketch(b, 1)
        if a.shape != b.shape:
            raise ValueError("pair batch shapes differ")
        out = np.fft.irfft(np.fft.rfft(a) * np.fft.rfft(b), n=self.dimension)
        if not np.all(np.isfinite(out)):
            raise ValueError("TensorSketch overflow")
        return out

    __call__ = sketch


def _allocate(width, proportions):
    """Largest remainder, deterministic tie break, exact fixed coordinate sum."""
    if width == 0:
        return (0,) * len(proportions)
    if width < len(proportions):
        raise ValueError("enabled block family needs at least one coordinate per block")
    # All blocks positive, then distribute remaining width proportionally.
    rest = width-len(proportions)
    exact = np.asarray(proportions, dtype=np.float64) * (rest/sum(proportions))
    take = np.floor(exact).astype(int)
    for i in np.argsort(-(exact-take), kind="stable")[:rest-int(take.sum())]:
        take[i] += 1
    return tuple(int(x)+1 for x in take)


def _normalise(a):
    # Scaling by the largest coordinate avoids overflow/underflow for finite
    # inputs. A truly zero field stays zero rather than becoming false evidence.
    maximum = np.max(np.abs(a), axis=-1, keepdims=True)
    unit = np.divide(a, maximum, out=np.zeros_like(a), where=maximum > 0)
    norms = np.linalg.norm(unit, axis=-1, keepdims=True)
    return np.divide(unit, norms, out=np.zeros_like(unit), where=norms > 0)


def _w_mask(weights, active):
    g = np.ones(3, dtype=np.float64) if weights is None else _finite_array(weights, (3,), dtype=np.float64)
    if np.any(g < 0) or np.any(g > 1):
        raise ValueError("activation weights must be in [0,1]")
    mask = np.ones(3, dtype=bool)
    if active is not None:
        mask[:] = False
        active = tuple(active)
        if len(active) == 3 and all(isinstance(a, (bool, np.bool_)) for a in active):
            mask[:] = active
        else:
            inds = tuple(_role_index(a) for a in active)
            if len(set(inds)) != len(inds):
                raise ValueError("duplicate active role")
            mask[list(inds)] = True
    return np.where(mask, g, 0.)


@dataclass(frozen=True)
class Composition:
    """Transient fixed-width key and explicit work counters.

    Inactive slots occupy reserved page coordinates but no direct/sketch
    computation. ``active_coordinates`` is not a FLOP or RAM measurement.
    ``blocks`` and geometry fields stay separately addressable; vector use by
    downstream consumers never sanctions averaging incompatible hypotheses.
    """
    vector: np.ndarray
    direct_slices: tuple[slice, ...]
    pair_slices: tuple[slice, ...]
    active_fields: tuple[int, ...]
    active_pairs: tuple[tuple[int, int], ...]
    weights: tuple[float, ...]
    active_coordinates: int
    direct_operations: int
    tensor_input_coordinates: int
    fft_forward_calls: int
    fft_inverse_calls: int

    @property
    def blocks(self):
        return tuple(self.vector[..., s] for s in self.direct_slices+self.pair_slices)


class GeometryComposer:
    """Independent role-specific direct lift + optional pair sketch blocks.

    ``width`` is the entire page key width (not width per representation).
    Direct dimensions are split among fields; relational dimensions among
    ordered role pairs with distinct hash seeds. Zero activation skips a
    field's projection and all its incident TensorSketch operations. Fixed
    slots avoid changing stored-key coordinates between activation patterns.

    Direct features are deterministic signed random projections of the true
    field geometry; a field's canonical coordinates are kept in Knowledge.
    """
    def __init__(self, layout=Layout(), width=256, direct_width=None, seed=0):
        if not isinstance(layout, Layout):
            raise ValueError("expected Layout")
        self.layout = layout
        self.width = _index(width, "page width")
        self.direct_width = self.width // 2 if direct_width is None else _index(direct_width, "direct width")
        if self.width <= 0 or not 0 <= self.direct_width <= self.width:
            raise ValueError("invalid page/direct budget")
        self.seed = _index(seed, "seed")
        self.direct_dims = _allocate(self.direct_width, layout.widths)
        self.pair_dims = _allocate(self.width-self.direct_width, (1, 1, 1))
        dims = self.direct_dims+self.pair_dims
        starts = np.cumsum((0,)+dims)
        slices = tuple(slice(int(starts[i]), int(starts[i+1])) for i in range(len(dims)))
        self.direct_slices, self.pair_slices = slices[:3], slices[3:]
        rng = np.random.default_rng(self.seed)
        seeds = rng.integers(0, np.iinfo(np.int64).max, len(PAIRS))
        self.projections = tuple(_immutable(rng.normal(size=(w, d)), np.float32)
                                 for w, d in zip(layout.widths, self.direct_dims))
        self.sketches = tuple(TensorSketch((layout.widths[i], layout.widths[j]), dim, int(s))
                              if dim else None
                              for (i, j), dim, s in zip(PAIRS, self.pair_dims, seeds))

    @property
    def parameter_nbytes(self):
        return sum(p.nbytes for p in self.projections) + sum(s.parameter_nbytes for s in self.sketches if s is not None)

    def compose(self, knowledge, weights=None, active=None):
        if not isinstance(knowledge, Knowledge) or knowledge.layout != self.layout:
            raise ValueError("knowledge layout mismatch")
        return self.compose_many(knowledge.fields, weights, active)

    def compose_many(self, fields, weights=None, active=None):
        """Batched operator with one explicit activation pattern per batch.

        Leading shapes must match. Counters describe one sample's operator,
        independent of the number batched; FFT calls are actual pair FFT
        stages invoked once over that batch.
        """
        if len(fields) != 3:
            raise ValueError("three role fields required")
        fs = tuple(np.asarray(f) for f in fields)
        shape = fs[0].shape[:-1]
        if any(f.ndim == 0 or f.dtype.kind not in "fiu" or f.shape != shape+(w,)
               for f, w in zip(fs, self.layout.widths)):
            raise ValueError("mismatched field dimensions, dtype or leading batch shapes")
        g = _w_mask(weights, active)
        selected = tuple(int(i) for i in np.flatnonzero(g))
        # Mix neither fields nor hypotheses; normalization below is local to
        # each computed block before a single optional transient key scaling.
        out = np.zeros(shape+(self.width,), dtype=np.float64)
        dops = tcoords = used = 0
        pairs = []
        normalised = {}
        for i in selected:
            if self.direct_dims[i] or any(sketch is not None and i in pair and all(g[j] > 0 for j in pair)
                                          for pair, sketch in zip(PAIRS, self.sketches)):
                normalised[i] = _normalise(_finite_array(fs[i], dtype=np.float64))
            dim = self.direct_dims[i]
            if dim:
                direct = np.where(normalised[i]@self.projections[i] >= 0, 1., -1.)
                # A zero field cannot provide arbitrary evidence through sign(0).
                direct = np.where(np.any(fs[i] != 0, axis=-1, keepdims=True), direct, 0.)
                out[..., self.direct_slices[i]] = direct * np.sqrt(g[i])
                dops += self.layout.widths[i] * dim
                used += dim
        for pair, sketch, slot, dim in zip(PAIRS, self.sketches, self.pair_slices, self.pair_dims):
            i, j = pair
            if sketch is None or g[i] == 0 or g[j] == 0:
                continue
            raw = sketch(normalised[i], normalised[j])
            out[..., slot] = _normalise(raw) * np.sqrt(dim*g[i]*g[j])
            pairs.append(pair)
            used += dim
            tcoords += sum(sketch.widths)
        # Standard RMS scale for comparison at the same page width. Inactive
        # blocks remain exactly zero. The normalization never touches h.
        out = _normalise(out)*np.sqrt(self.width)
        return Composition(_immutable(out, np.float32), self.direct_slices, self.pair_slices,
                           selected, tuple(pairs), tuple(float(w) for w in g), used, dops, tcoords,
                           2*len(pairs), len(pairs))
