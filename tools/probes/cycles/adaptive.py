"""Training-only decisions. Also usable by the standard-library evidence reader."""
from __future__ import annotations

import math

SCHEDULE = "ABCBCBCBCD"
CONTROLS = (3, 10)
RESERVE = .2


def margins(fit):
    """The pair fails if either the word or the stop loses its competition."""
    pairs = {}
    for row in fit["checks"]:
        if row["source"] != "last":
            continue
        key = row["key"]
        pair = pairs.setdefault(key, [])
        if row["position"] != len(pair) or not math.isfinite(row["installed"]):
            raise ValueError("unmatched or non-finite decision")
        pair.append(row["installed"])
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("incomplete latest pair")
    return {k: min(p) for k, p in pairs.items()}


def alternatives(counts, history, recent):
    """A weak new read alone is insufficient. Require evidence against its history."""
    if (set(counts) != set(history) or set(counts) != set(recent)
            or any(type(n) is not int or n not in (1, 2, 3) for n in counts.values())
            or not all(math.isfinite(x) for x in (*history.values(), *recent.values()))):
        raise ValueError("invalid candidate support")
    weak = [k for k in counts if counts[k] > 1 and history[k] < RESERVE and recent[k] > history[k]]
    candidates = {"history": {}}
    if weak:
        candidates["trim"] = {k: 1 for k in weak}
        revise = {k: counts[k]-1 for k in weak}
        if revise != candidates["trim"]:
            candidates["refresh"] = revise
    return candidates


def choose(plans, readings):
    """Require a strict gain and veto any newly failed latest pair, including STOP."""
    baseline = readings["history"]
    if set(plans) != set(readings) or plans["history"] or not baseline:
        raise ValueError("inconsistent decision table")
    outcomes = {}
    for name, remove in plans.items():
        values = readings[name]
        if set(values) != set(baseline) or not all(map(math.isfinite, values.values())):
            raise ValueError("inconsistent margin table")
        veto = [k for k in baseline if baseline[k] > 0 and values[k] <= 0]
        cost = [sum(v <= 0 for v in values.values()), sum(v < RESERVE for v in values.values()),
                sum(remove.values())]
        outcomes[name] = dict(veto=veto, cost=cost)
    winner = min((n for n in plans if not outcomes[n]["veto"]), key=lambda n: outcomes[n]["cost"])
    return winner, outcomes
