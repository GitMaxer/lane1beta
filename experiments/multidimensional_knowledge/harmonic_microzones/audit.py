"""Reproduce HMT-64 qualification on synthetic canonical VSA addresses.

From repository root:
  python -m experiments.multidimensional_knowledge.harmonic_microzones.audit
No Flat/G3 checkpoint, torch, train, or language claim.
"""
from __future__ import annotations

import json
import platform
from statistics import median
from time import perf_counter

import numpy as np

from ziwago.core import harmonic_microzones as h


def rows(rng, n):
    # Draw without replacement, rejection-sampling only the duplicate rows.
    x = rng.integers(0, 256, (n, 8, 5), dtype=np.int16)
    while True:
        s = np.sort(x, axis=-1)
        bad = np.any(s[..., 1:] == s[..., :-1], axis=-1)
        if not bad.any():
            return s
        x[bad] = rng.integers(0, 256, (int(bad.sum()), 5), dtype=np.int16)


def pair(ids, before, shift):
    return h.PairBatch(tuple(ids), before, h.shift_bins(before, shift),
                       np.ones(before.shape[:2], dtype=bool))


def audit(seed):
    rng = np.random.default_rng(seed)
    x = rows(rng, 256)
    shifted = rng.integers(-256, 256, 8)
    shifted[0] = 0
    z = h.encode(x)
    w = h.rotate(z, shifted)
    reference = h.encode(h.shift_bins(x, shifted))
    restored = h.unrotate(w, shifted)
    fit = pair((f"{seed}-f{i}" for i in range(8)), x[:8], shifted)
    held = pair((f"{seed}-v{i}" for i in range(8)), x[8:16], shifted)
    qualified = h.calibrate_transport(fit, held)
    fresh = h.encode(x[16:])
    predicted = qualified.apply(fresh, modules=list(range(8)))
    truth = h.encode(h.shift_bins(x[16:], shifted))
    wrong = h.PairBatch(held.ids, held.before, rows(rng, 8), held.observed)
    wrong_law = h.calibrate_transport(fit, wrong)
    lo, hi = h.overlap_bounds(z[0], z)
    overlap = h.sparse_overlap(x[0], x)
    return {
        "seed": seed,
        "distinct_fit_ids": len(fit.ids),
        "distinct_validation_ids": len(held.ids),
        "qualified_modules": sum(e.status == "qualified" for e in qualified.modules),
        "random_validation_qualified_modules": sum(e.status == "qualified" for e in wrong_law.modules),
        "fresh_modules": len(fresh) * 8,
        "fresh_correct_modules_at_1e-12": int((np.max(abs(predicted-truth),axis=-1) < 1e-12).sum()),
        "shift_equivariance_max_abs_error_f64": float(np.max(abs(w-reference))),
        "inverse_max_abs_error_f64": float(np.max(abs(restored-z))),
        "untouched_block_bit_exact_rows": sum(a.tobytes() == b.tobytes() for a,b in zip(w[:,0],z[:,0])),
        "untouched_block_rows": len(x),
        "overlap_bounds_contained": int(((lo <= overlap) & (overlap <= hi)).sum()),
        "overlap_bounds_total": int(overlap.size),
        "overlap_bounds_exact": int((lo == hi).sum()),
        "overlap_bounds_mean_width": float((hi-lo).mean()),
    }


def median_ms(fn, repetitions=9):
    fn()
    elapsed = []
    for _ in range(repetitions):
        start = perf_counter()
        fn()
        elapsed.append((perf_counter()-start)*1000)
    return median(elapsed)


def performance():
    rng = np.random.default_rng(20261231)
    x = rows(rng, 4096)
    w = rng.standard_normal((64,2048),dtype=np.float32) / np.float32(np.sqrt(40))
    offsets = np.arange(8)[:,None]*256
    def legacy_style():
        # Sorted canonical bins, indexed gather + sum as in native table.
        # NumPy reference only, does not call the Torch native operator.
        index = (np.sort(x,axis=-1)+offsets).reshape(len(x),40)
        # Match the HMT chunking rather than penalize the dense projection
        # through a single unnecessarily large batch temporary.
        out = np.empty((len(x),64),np.float32)
        for start in range(0,len(x),1024):
            out[start:start+1024] = w[:,index[start:start+1024]].sum(axis=-1).T
        return out
    def harmonic():
        return h.encode(x,dtype=np.float32).reshape(len(x),64)
    def set_change():
        y = x.copy()
        s = np.zeros(8,dtype=int); s[3]=37
        y[:] = h.shift_bins(x,s)
        ix = (x+offsets).reshape(len(x),40)
        iy = (y+offsets).reshape(len(y),40)
        # One row and one module intervention, compared on both bases.
        a = w[:,ix[0]].sum(axis=-1)
        b = w[:,iy[0]].sum(axis=-1)
        hv,hw = h.encode(x[0]),h.encode(y[0])
        return int(np.count_nonzero(a!=b)), int(np.count_nonzero(np.any(hv!=hw,axis=1)))
    old_ms,new_ms = median_ms(legacy_style),median_ms(harmonic)
    dense_changed, blocks_changed = set_change()
    return {
        "rows":len(x), "repetitions":9,
        "legacy_style_numpy_ms_median":old_ms,
        "hmt_numpy_ms_median":new_ms,
        "observed_ratio": old_ms/new_ms,
        "legacy_style_gather_scalars_per_row":64*40,
        "hmt_gather_scalars_per_row":8*8*5,
        "legacy_projection_f32_table_bytes":w.nbytes,
        "hmt_f64_basis_plus_phase_table_bytes":h._BASIS.nbytes+h._PHASE.nbytes,
        "dense_output_coordinates_changed_by_single_module_shift":dense_changed,
        "hmt_blocks_changed_by_single_module_shift":blocks_changed,
        "parity_claim":False,
    }


def main():
    report = {
        "geometry": h.GEOMETRY_ID,
        "base_commit":"14e178835ac089624a72da50562501dbbfc0e0ff",
        "scope":"synthetic canonical SDR; NumPy CPU; no native/G3 ticks",
        "python":platform.python_version(), "numpy":np.__version__,
        "seeds":[audit(s) for s in (71,83,997)],
        "performance":performance(),
    }
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
