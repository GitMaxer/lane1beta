"""One training-only protection decision per waking lesson. Policy uses no torch."""
from __future__ import annotations

import math

THREE = "flat.cycles.waking.v1"
TEN = "flat.reconsolidation.waking.v1"


def interference(before, after):
    """Both positions must have won on the same pair at the last wake."""
    if (before.keys() != after.keys()
            or any(len(v) != 2 or not all(map(math.isfinite, v))
                   for d in (before, after) for v in d.values())):
        raise ValueError("inconsistent old pairs")
    return [k for k in before if min(before[k]) > 0 >= min(after[k])]


def stored_margins(loop, memory, cases, tick):
    """Read only previous-wake training pairs. Do not query old or heldout prompts."""
    from tools.probes.wake.protection import score

    result = {}
    for q in cases:
        if q.split != "train" or q.key in result:
            raise ValueError("duplicate or heldout cue")
        rows = memory.items.get(q.key)
        if rows and rows[-1][0] == tick:
            _, x, y = rows[-1]
            if y != (q.target, 50256):
                raise ValueError("unmatched trace")
            result[q.key] = score(loop.w_projector, x, y)[0]
    return result


def decide(before, after, stop, targets, available):
    """Never use yesterday's example as proof of coverage of today's lesson."""
    degraded = interference(before, after)
    missing = sorted(set(targets) - set(available))
    skip = ("no_signal" if not (stop or degraded) else "missing_target" if missing else None)
    return dict(prior=before, current=after, degraded=degraded, missing=missing, skip=skip)


def verdict(fit, degraded, stop):
    """Require measurable repair on at least one trigger, in addition to the guard."""
    if fit["skip"]:
        return fit["skip"]
    pairs = {}
    for r in fit["checks"]:
        if r["source"] == "last":
            pairs.setdefault(r["key"], []).append(r)
    if any(len(pairs[k]) != 2 for k in [*degraded, *stop]):
        raise ValueError("incomplete waking repair")
    if any(min(r["installed"] for r in pairs[k]) > 0 for k in degraded):
        return None
    if any(pairs[k][0]["installed"] > pairs[k][0]["before"] for k in stop):
        return None
    return "no_repair"
