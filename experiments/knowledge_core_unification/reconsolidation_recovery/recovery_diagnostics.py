"""Detached recovery/interference diagnostics extracted from exact
codex/adaptive-reconsolidation 39a40acffa1141b4404bd6725e71f6adc0911bc8.

Input rows must be already externally verified ordinary two-position
training observations. These routines neither authenticate a receipt nor
establish acquisition or semantic truth. Wake continuity means observed
later wakes and final delay only; it is not every intervening physical tick.
No native owner, memory writes, checkpoint or training intervention.
"""
import numpy as np

def follow_recoveries(cycles, late):
    """Track previously lost training answers without credit for a later relearning."""
    surviving = set(late)
    following = None
    for cycle in reversed(cycles):
        awake = set(cycle["adaptive"])
        restored = awake.intersection(cycle["lost_before_sleep"])
        cycle["restored"] = sorted(restored)
        # A fresh lesson or a daytime correction can intervene before the next panel.
        cycle["next_pre"] = (sorted(restored.intersection(following["pre"]))
                             if following is not None else None)
        cycle["unbroken_wakes_and_delay"] = sorted(restored & surviving)
        surviving &= awake
        following = cycle


def check_drift(previous, family, decision, pre):
    """Compare old wake inputs with new free behavior, without mixing their features."""
    prior = {k: row["full_rank"] for k, row in previous.items()
             if row["family"] != family and row["exact_eos"]
             and all(r["margin"] > 0 for r in row["full_rank"])}
    checks = decision["fits"]["history"]["checks"] if decision else []
    gaps = {(r["key"], r["position"], r["feature"]): r["before"] for r in checks}
    scored, failed = [], []
    for k, pair in prior.items():
        now = [gaps.get((k, i, p["feature_sha256"])) for i, p in enumerate(pair)]
        if None not in now:
            scored.append(k)
            if min(now) <= 0:
                failed.append(k)
    return dict(eligible=sorted(prior), scored=sorted(scored), predicted=sorted(failed),
                lost=sorted(set(scored)-pre))


def interference(before, after):
    """An old sequence fails when either its word or its STOP loses."""
    if (before.keys() != after.keys() or any(len(v) != 2 or not np.isfinite(v).all()
                                            for d in (before, after) for v in d.values())):
        raise ValueError("inconsistent old pairs")
    return [k for k in before if min(before[k]) > 0 >= min(after[k])]

def trace_time_coverage(keys, stored_ticks, expected_tick):
    """Distinguish stored-pair recency from observation recency.
    Exact repeated features may be physically observed at the expected tick
    but deduplicated in the trace bank. A stale stored pair cannot establish
    latest observation nor be treated as failed generation.
    """
    if type(expected_tick) is not int or expected_tick < 0:
        raise ValueError("invalid expected tick")
    keys = tuple(keys)
    if any(type(k) is not str or not k for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("invalid key inventory")
    out = {"fresh_stored": [], "stale_stored": [], "missing_stored": []}
    for key in keys:
        history = stored_ticks.get(key, ())
        if any(type(t) is not int or t < 0 or t > expected_tick for t in history) or any(
                a >= b for a, b in zip(history, history[1:])):
            raise ValueError("invalid stored trace chronology")
        group = ("missing_stored" if not history else
                 "fresh_stored" if history[-1] == expected_tick else "stale_stored")
        out[group].append(key)
    out["requested"] = len(keys)
    out["latest_observation_coverage_known"] = False
    return out
