"""Estimate forgetting on trained prompts and reweight native trajectory starts."""
from __future__ import annotations

import math


def measured_response(row, eos):
    """Use only the free word and, if its prefix matched, the free STOP decision."""
    ranks = row["full_rank"]
    if row["split"] != "train" or not row["native_surface_verified"] or not ranks:
        raise ValueError("expected verified free training output")
    target = row["target"]
    decisions = row["decision_ids"]
    exact = decisions == [target, eos] and row["learned_eos"] and not row["eventless_decisions"]
    if exact != row["exact_eos"]:
        raise ValueError("word and stop disagree")
    margins = []
    for pos, gold in enumerate((target, eos)):
        if pos and decisions[:1] != [target]:
            break
        if pos >= len(ranks):
            raise ValueError("missing decision")
        record = ranks[pos]
        if (record["target"] != gold or record["prefix"] != decisions[:pos]
                or record["full_vocabulary_count"] != 50257):
            raise ValueError("invalid native prefix")
        if not record["eventful"]:
            if exact or len(decisions) != pos:
                raise ValueError("selection on a silent event")
            return False, "silent", margins
        if (not math.isfinite(record["margin"]) or len(decisions) <= pos
                or record["winner"] != decisions[pos]):
            raise ValueError("invalid native margin")
        margins.append(record["margin"])
    return exact, "exact" if exact else ("word" if len(margins) == 1 else "stop"), margins


def forgetting(history, current, eos):
    """An error alone is insufficient. Require a previously acquired free sequence."""
    observations = list(history) + [current]
    if len(observations) < 2 or any(
            (r["case_id"], r["target"], r["family"]) !=
            (current["case_id"], current["target"], current["family"]) for r in observations):
        raise ValueError("mismatched learning history")
    *past, now = [measured_response(r, eos) for r in observations]
    learned = [m for ok, _, m in past if ok]
    if not learned:
        return dict(risk=0., reason="unacquired", baseline=None)
    # Choose one actual earlier response, not the best token from separate trials.
    baseline = max(learned, key=min)
    if not now[0]:
        return dict(risk=1., reason="lost_" + now[1], baseline=baseline)
    drops = [max(0., 1. - b/a) if a > 0 else 0. for a, b in zip(baseline, now[2])]
    risk = min(1., max(drops))
    return dict(risk=risk, reason="weaker" if risk else "stable", baseline=baseline)


def condition_windows(prior, windows, risks):
    """Condition the native lottery on the highest-risk supported intact windows."""
    n = len(prior)
    if (not n or len(risks) != n or len(windows) != n or not windows[0]
            or any(not 0 <= v <= 1 for v in [*prior, *risks])
            or not math.isclose(sum(prior), 1., abs_tol=1e-5)):
        raise ValueError("invalid risk or prior")
    scores = []
    for path in windows:
        if (len(path) != len(windows[0]) or len(set(path)) != len(path)
                or any(type(i) is not int or not 0 <= i < n for i in path)
                or any(abs(a-b) != 1 for a, b in zip(path, path[1:]))):
            raise ValueError("invalid native trajectory")
        scores.append(math.fsum(risks[i] for i in path) / len(path))
    best = max(v for v, p in zip(scores, prior) if p > 0)
    weights = [p if v == best else 0. for p, v in zip(prior, scores)]
    if weights == list(prior):
        return list(prior), scores
    total = sum(weights)
    return [p / total for p in weights], scores
