"""Detached SLL interference ledger; no inference or online-plasticity hooks.

Inputs must already come from a caller's observed physical receipts. This module
never authenticates provenance, manufactures a missing read, edits a projector,
or changes a native token decision. All scores here are float64 diagnostic dots.
"""
from __future__ import annotations

import math
import numpy as np


def _vector(value, size, name):
    v = np.asarray(value)
    if v.shape != (size,) or v.dtype.kind != "f" or not np.isfinite(v).all():
        raise ValueError(f"{name}: expected finite floating vector of length {size}")
    return v.astype(np.float64, copy=False)


def _inventory(ids, target, eos):
    ids = tuple(ids)
    if (len(ids) < 2 or any(type(i) is not int or i < 0 for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("need a unique ordered token inventory")
    cols = {token: j for j, token in enumerate(ids)}
    if type(target) is not int or type(eos) is not int or target not in cols or eos not in cols:
        raise ValueError("target or EOS outside registered inventory")
    return ids, cols


def _weights(value, n, name):
    w = np.asarray(value)
    if w.ndim != 2 or not w.shape[0] or w.shape[1] != n or w.dtype.kind != "f":
        raise ValueError(f"{name}: invalid feature/vocabulary geometry")
    return w


def _scores(x, w, block):
    # Bound conversion workspace; never materialize a full float64 shadow W.
    out = np.empty(w.shape[1], dtype=np.float64)
    for start in range(0, w.shape[1], block):
        end = min(start + block, w.shape[1])
        tile = w[:, start:end].astype(np.float64, copy=False)
        if not np.isfinite(tile).all():
            raise ValueError("nonfinite projector")
        out[start:end] = x @ tile
    if not np.isfinite(out).all():
        raise ValueError("nonfinite direct scores")
    return out


def _rank(scores, ids, y):
    mask = scores.copy()
    mask[y] = -np.inf
    c = int(mask.argmax())
    return {
        "winner": ids[int(scores.argmax())],
        "competitor": ids[c],
        "target_score": float(scores[y]),
        "margin": float(scores[y] - scores[c]),
        "rank": 1 + int((scores > scores[y]).sum()),
        "worst_rank": int((scores >= scores[y]).sum()),
    }


def _read_or_none(read, present, width):
    if type(present) is not bool:
        raise ValueError("event availability must be explicit bool")
    if not present:
        if read is not None:
            raise ValueError("eventless observation must not supply a read")
        return None
    if read is None:
        raise ValueError("eventful observation lacks read")
    v = _vector(read, width, "eventful read")
    if not np.any(v):
        raise ValueError("eventful read is zero")
    return v


def margin_attribution(w_before, w_after, *, token_ids, target, eos,
                       read_before, read_after, event_before, event_after,
                       candidate_ids=(), block=1024):
    """Compare matched case/prefix observations at two projector snapshots.

    Caller must independently verify actual native event provenance and matched
    prompt/prefix/owner. The returned winners are *diagnostic dot* winners, not
    the raw runtime's argmax; roundoff and ties can change order. If either
    side lacks an event, attribution is undefined. Retain the observed side.
    Each pair uses a fixed competitor across time, including old and new
    strongest competitors so a changing argmax is not silently conflated.
    """
    ids, cols = _inventory(token_ids, target, eos)
    if type(block) is not int or not 1 <= block <= 4096:
        raise ValueError("invalid bounded score block")
    w0 = _weights(w_before, len(ids), "before")
    w1 = _weights(w_after, len(ids), "after")
    if w0.shape != w1.shape:
        raise ValueError("projector geometry changed")
    x0 = _read_or_none(read_before, event_before, w0.shape[0])
    x1 = _read_or_none(read_after, event_after, w1.shape[0])
    supplied = tuple(candidate_ids)
    if any(type(c) is not int or c not in cols for c in supplied):
        raise ValueError("candidate outside inventory")
    y = cols[target]
    r0 = _rank(_scores(x0, w0, block), ids, y) if event_before else None
    r1 = _rank(_scores(x1, w1, block), ids, y) if event_after else None
    result = {"event_before": event_before, "event_after": event_after,
              "vocabulary_count": len(ids), "target": target, "eos": eos,
              "before": r0, "after": r1, "pairs": [],
              "score_kind": "detached_float64_dot", "competitor_switched": None,
              "attribution_available": event_before and event_after}
    if not result["attribution_available"]:
        return result
    result["competitor_switched"] = r0["competitor"] != r1["competitor"]
    rivals = tuple(dict.fromkeys((*supplied, eos, r0["competitor"], r1["competitor"])))
    for candidate in rivals:
        if candidate == target:
            continue
        c = cols[candidate]
        d0 = w0[:, y].astype(np.float64) - w0[:, c].astype(np.float64)
        d1 = w1[:, y].astype(np.float64) - w1[:, c].astype(np.float64)
        old = float(x0 @ d0)
        new = float(x1 @ d1)
        w_drift = float(((x0 + x1) * .5) @ (d1 - d0))
        read_drift = float((x1 - x0) @ ((d1 + d0) * .5))
        residual = new - old - w_drift - read_drift
        if not all(map(math.isfinite, (old, new, w_drift, read_drift, residual))):
            raise ValueError("nonfinite pair attribution")
        result["pairs"].append({"competitor": candidate, "margin_before": old,
                                "margin_after": new, "w_drift": w_drift,
                                "read_drift": read_drift, "closure_residual": residual})
    return result


def fixed_sgd_interference(w_before, w_after, *, token_ids, old_target, new_target,
                           read_old, read_new, probabilities, gain):
    """Compare actual represented W delta with the *one-step* SGD identity.

    Only plain SGD, fixed vocabulary, no decay/renormalization/extra writer
    qualifies. The caller must attest these conditions and eventful reads.
    Probabilities must be the actual pre-step full ordered softmax, not an
    inference shortlist. A nonzero residual is evidence, not silently vetoed.
    """
    ids, cols = _inventory(token_ids, old_target, new_target)
    if old_target == new_target:
        raise ValueError("distinct old/new pair needed")
    if (type(gain) not in (int, float) or not math.isfinite(gain) or gain <= 0):
        raise ValueError("positive finite gain needed")
    w0 = _weights(w_before, len(ids), "before")
    w1 = _weights(w_after, len(ids), "after")
    if w0.shape != w1.shape:
        raise ValueError("projector geometry changed")
    x = _read_or_none(read_old, True, w0.shape[0])
    z = _read_or_none(read_new, True, w0.shape[0])
    p = _vector(probabilities, len(ids), "full ordered probabilities")
    if np.any((p < 0) | (p > 1)) or not math.isclose(float(p.sum()), 1., abs_tol=2e-6):
        raise ValueError("invalid softmax probabilities")
    a, b = cols[old_target], cols[new_target]
    # Check all columns by bounded tiles; no scores from omitted competitors.
    _scores(z, w0, 1024)
    _scores(z, w1, 1024)
    delta = ((w1[:, a].astype(np.float64) - w0[:, a].astype(np.float64))
             - (w1[:, b].astype(np.float64) - w0[:, b].astype(np.float64)))
    overlap = float(x @ z)
    norm2 = float(z @ z)
    scale = float(gain) * (float(p[a]) + 1. - float(p[b]))
    expected_a = -scale * overlap
    expected_b = scale * norm2
    measured_a = float(x @ delta)
    measured_b = float(-z @ delta)
    if not all(map(math.isfinite, (overlap, norm2, expected_a, expected_b,
                                  measured_a, measured_b))) or norm2 <= 0:
        raise ValueError("unrepresentable interference")
    return {
        "old_target": old_target, "new_target": new_target, "gain": float(gain),
        "overlap": overlap, "new_read_norm_squared": norm2,
        "geometric_cost_per_new_margin": overlap / norm2,
        "old_margin_delta_expected": expected_a, "old_margin_delta_measured": measured_a,
        "new_margin_delta_expected": expected_b, "new_margin_delta_measured": measured_b,
        "old_delta_residual": measured_a - expected_a,
        "new_delta_residual": measured_b - expected_b,
    }
