"""Branch-local geometric transport into the existing physical dendritic contacts.

The native tree partitions a 64-D afferent into seven disjoint masks.  A
logical lane is NOT a native 64-D branch: this operator compresses that lane
into only its own physical contact slots.  The balanced signed chart is a
partial isometry with orthonormal rows (no gain or dense outer product).
Neither role vectors nor native synapses are mutated.  No HKB or decoder.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

BRANCHES = 7
WIDTH = 64
MODES = ('balanced', 'gather', 'dense', 'flat')


def _frozen(x, dtype=np.float32):
    p = np.ascontiguousarray(x, dtype=dtype)
    if p.dtype.kind == 'f' and not np.isfinite(p).all():
        raise ValueError('unrepresentable chart value')
    return np.frombuffer(p.tobytes(),dtype=p.dtype).reshape(p.shape)


@dataclass(frozen=True, eq=False)
class ContactFrame:
    values: np.ndarray           # existing physical [64] carrier
    branch_values: np.ndarray    # [7,64]; supports are disjoint
    active: tuple[bool, ...]
    energy: tuple[float, ...]
    mode: str
    contact_count: int
    per_branch_count: tuple[int, ...]
    multiply_adds: int           # conservative operating count, not measured hardware energy
    source_squared_norm: float
    pre_budget_squared_norm: float
    delivered_squared_norm: float
    

class ContactProjector:
    """Fixed local chart tied to the *actual* physical contact mask.

    Balanced bins have sizes differing by at most one.  A column goes into
    exactly one signed bin per lane, weight +/-1/sqrt(bin_count).  Rows have
    disjoint support and unit norm, hence ||P x|| <= ||x||.  The transpose is
    the orthogonal reconstruction on the retained row space, not a 64D inverse.
    Dense QR is a strong same-width comparison; it is allocated lazily.
    """
    def __init__(self, branch_mask, seed=0):
        mask = np.asarray(branch_mask)
        if mask.shape != (BRANCHES, WIDTH) or not np.all((mask == 0) | (mask == 1)):
            raise ValueError('binary native [7,64] contact mask required')
        mask = mask.astype(bool)
        if not np.all(mask.sum(axis=0) == 1) or not np.all(mask.sum(axis=1) > 0):
            raise ValueError('mask must partition all contacts with every branch present')
        if type(seed) is not int or seed < 0:
            raise ValueError('nonnegative seed')
        self.mask = _frozen(mask, bool)
        self.seed = seed
        self.indices = tuple(_frozen(np.flatnonzero(row), np.int64) for row in mask)
        physical_bins = []
        weights_rows = []
        self._dense = None
        rng = np.random.default_rng(seed)
        for ids in self.indices:
            p = rng.permutation(WIDTH)
            bins = np.empty(WIDTH, np.int64)
            bins[p] = np.arange(WIDTH) % len(ids)
            cnt = np.bincount(bins, minlength=len(ids))
            sign = rng.choice(np.array([-1., 1.]), WIDTH)
            weights = sign / np.sqrt(cnt[bins])
            physical_bins.append(ids[bins])
            weights_rows.append(weights)
        self._physical_bins = _frozen(physical_bins, np.uint8)
        self._weights = _frozen(weights_rows, np.float64)

    @property
    def sparse_map_bytes(self):
        return self.mask.nbytes + self._physical_bins.nbytes + self._weights.nbytes + sum(x.nbytes for x in self.indices)

    def _dense_maps(self):
        if self._dense is None:
            rng = np.random.default_rng(self.seed ^ 0x540A1)
            self._dense = tuple(_frozen(np.linalg.qr(rng.normal(size=(WIDTH, len(ids))), mode='reduced')[0].T, np.float64)
                                for ids in self.indices)
        return self._dense

    def chart(self, branch, mode='balanced'):
        """Debug/test dense materialization; never used in balanced transport."""
        n = len(self.indices[branch])
        if mode == 'dense': return self._dense_maps()[branch].copy()
        p = np.zeros((n, WIDTH), np.float64)
        if mode == 'gather': p[np.arange(n), self.indices[branch]] = 1.
        elif mode == 'balanced':
            bins = np.searchsorted(self.indices[branch], self._physical_bins[branch])
            p[bins, np.arange(WIDTH)] = self._weights[branch]
        else: raise ValueError('unknown chart')
        return p

    def project(self, lanes, *, mode='balanced', active=None, energy=None, budget=WIDTH, min_energy=.1):
        values = np.asarray(lanes)
        if values.dtype.kind not in 'fiu' or values.shape != (BRANCHES, WIDTH) or not np.isfinite(values).all():
            raise ValueError('finite real [7,64] logical lanes')
        x = np.asarray(values, np.float64)
        if not np.isfinite(x).all() or np.max(np.abs(x)) > np.finfo(np.float32).max:
            raise ValueError('finite [7,64] logical lanes')
        if mode not in MODES or type(budget) is not int or not 0 <= budget <= WIDTH:
            raise ValueError('transport mode or contact budget')
        if active is None: active = np.ones(BRANCHES, bool)
        active = np.asarray(active)
        if active.shape != (BRANCHES,) or not np.all((active == 0) | (active == 1)):
            raise ValueError('binary lane mask')
        if energy is None: energy = np.ones(BRANCHES, np.float64)
        e = np.asarray(energy, np.float64)
        if e.shape != (BRANCHES,) or not np.isfinite(e).all() or np.any((e < 0) | (e > 1)):
            raise ValueError('normalized branch energy values')
        if not np.isfinite(min_energy) or not 0 <= min_energy <= 1:
            raise ValueError('energy threshold')
        allowed = active.astype(bool) & (e >= min_energy) & (e > 0)
        out = np.zeros((BRANCHES, WIDTH), np.float64)
        raw = x[allowed]
        src_norm = float(np.sum(raw * raw))
        if not np.isfinite(src_norm): raise ValueError('unrepresentable input norm')
        work = 0
        # Same bank/physical contacts. Flat deliberately discards role identity.
        # Do not amplify a near-cancelling pooled source to match typed norm.
        if mode == 'flat' and len(raw):
            pooled = raw.mean(axis=0)
            work += WIDTH * len(raw)
        if mode in ('balanced', 'flat') and len(raw):
            # All seven charts share one bounded scatter, but the bin ranges
            # are disjoint physical contacts, never a shared semantic sum.
            v = np.where(allowed[:, None], pooled[None, :] if mode == 'flat' else x, 0.)
            live = np.flatnonzero(v)
            ids = self._physical_bins.ravel()[live]
            z = np.bincount(ids, weights=v.ravel()[live]*self._weights.ravel()[live], minlength=WIDTH)
            out = self.mask * z[None, :] * e[:, None]
            work += len(live) + int(np.count_nonzero(self.mask[allowed]))
        elif mode == 'gather':
            out = np.where(allowed[:, None] & self.mask, x*e[:, None], 0.)
            work += 2 * int(np.count_nonzero(self.mask[allowed]))
        elif mode == 'dense':
            for b in np.flatnonzero(allowed):
                ids = self.indices[b]
                out[b, ids] = (self._dense_maps()[b] @ x[b]) * e[b]
                work += len(ids) * (WIDTH+1)
        pre_norm = float(np.sum(out * out))
        # One contact per nonzero active branch when feasible, then strongest
        # remaining absolute drives. If insufficient, the strongest branch
        # maxima win. Stable ties; no external labels or extra native ticks.
        flat = out.sum(axis=0)
        candidates = np.flatnonzero(flat)
        if len(candidates) > budget:
            maximum = np.argmax(np.abs(out), axis=1)
            maxima = maximum[out[np.arange(BRANCHES), maximum] != 0]
            def order(ids):
                return ids[np.lexsort((ids, -np.abs(flat[ids])))]
            keep = np.zeros(WIDTH, bool)
            first = order(maxima)[:budget]
            keep[first] = True
            if len(first) < budget:
                keep[order(candidates[~keep[candidates]])[:budget-len(first)]] = True
            out[:, ~keep] = 0.
            flat = out.sum(axis=0)
        if np.max(np.abs(out)) > np.finfo(np.float32).max:
            raise ValueError('physical output exceeds FP32 range')
        out = _frozen(out)
        flat = _frozen(out.sum(axis=0))  # disjoint supports, no accumulation loss
        counts = tuple(int(i) for i in np.count_nonzero(out, axis=1))
        v64 = out.astype(np.float64)
        return ContactFrame(flat, out, tuple(bool(a) for a in allowed),
                            tuple(float(a) for a in e), mode, sum(counts), counts, work,
                            src_norm, pre_norm, float(np.sum(v64 * v64)))

    def reconstruct(self, frame):
        """Project back into each logical lane's retained subspace (diagnostic)."""
        if not isinstance(frame, ContactFrame) or frame.mode == 'flat':
            raise ValueError('typed frame with identifiable lanes required')
        out = np.zeros((BRANCHES, WIDTH), np.float64)
        for b, ids in enumerate(self.indices):
            row = np.asarray(frame.branch_values[b, ids], np.float64)
            if frame.mode == 'balanced': out[b] = frame.branch_values[b,self._physical_bins[b]] * self._weights[b]
            elif frame.mode == 'gather': out[b, ids] = row
            else: out[b] = self._dense_maps()[b].T @ row
        return _frozen(out)
