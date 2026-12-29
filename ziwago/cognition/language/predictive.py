"""Induce shared operators from unordered, binary-attribute observations.

A hypothesis predicts a multiset of facts for each subject. Compare counts
instead of assigning distinct identities to indistinguishable observations.
All evidence is local to one explicitly finished, bounded transcript.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import product

import torch

from .episodic import Session, _sign
from .operator_memory import MAX_SPAN, MIN_SUPPORT, _update, require_operator_learning
from .operator_stream import feed_text

MAX_UNITS = 256
MAX_KEYS = 14  # At most 16,384 sign vectors. Do not truncate a tie.


class PredictiveSession(Session):
    def close_unit(self, core, delimiter, memory):
        event = self.read_unit(core, delimiter)
        if self.clock > MAX_UNITS:
            raise ValueError("Predictive transcript exceeds the observation budget")
        return memory, event


def _suffixes(span):
    for length in range(min(MAX_SPAN, len(span)), 0, -1):
        yield span[-length:]


def _tracks(visits):
    """Keep complete tracks on one axis. A rare modifier taints its whole track."""
    groups = defaultdict(list)
    for v in visits:
        groups[v.head].append(v)
    eligible, skipped = {}, {}
    for head, rows in sorted(groups.items()):
        n = sum(bool(v.span) for v in rows)
        if any(v.context for v in rows):
            skipped[head] = "context"
        elif not n or 2*n != len(rows):
            skipped[head] = "incomplete"
        else:
            # Check every pair, including the orientation of its sign relative
            # to the reference. Pairwise threshold similarity isn't transitive.
            signs = [_sign(rows[0], v) for v in rows]
            if not all(signs) or any(
                _sign(a, b) != signs[i] * signs[j]
                for i, a in enumerate(rows) for j, b in enumerate(rows[:i])
            ):
                skipped[head] = "mixed_axes"
            else:
                eligible[head] = list(zip(rows, signs, strict=True))
    while eligible:
        support = Counter()
        for track in eligible.values():
            support.update({key for v, _ in track for key in _suffixes(v.span)})
        drop = []
        for head, track in eligible.items():
            if any(v.span and not any(support[key] >= MIN_SUPPORT for key in _suffixes(v.span))
                   for v, _ in track):
                drop.append(head)
        if not drop:
            keys = {v.at: next(k for k in _suffixes(v.span) if support[k] >= MIN_SUPPORT)
                    for track in eligible.values() for v, _ in track if v.span}
            return eligible, skipped, keys
        for head in drop:
            skipped[head] = "rare_suffix"
            del eligible[head]
    return {}, skipped, {}


@dataclass(frozen=True)
class Hypotheses:
    tracks: dict
    key_at: dict
    keys: list
    pool: list
    report: dict


def prepare(visits):
    """Intersect the observations without changing operator memory."""
    tracks, skipped, key_at = _tracks(visits)
    keys = sorted(set(key_at.values()))
    report = dict(keys=[list(k) for k in keys], tested=0, survivors=0, constraints=[],
                  skipped=[dict(head=h, reason=r) for h, r in sorted(skipped.items())],
                  positive=[], predictions=[], writes=[])
    if not keys or len(keys) > MAX_KEYS:
        report["status"] = "capacity" if keys else "no_evidence"
        return Hypotheses(tracks, key_at, keys, [], report)

    index = {k: i for i, k in enumerate(keys)}
    # For equal cardinalities and two outcomes, equality of signed sums
    # is equivalent to equality of both counts and guarantees a bijection.
    pool = list(product((-1, 1), repeat=len(keys)))
    report["tested"] = len(pool)
    for head, track in tracks.items():
        coefficients = Counter()
        observed = 0
        for v, side in track:
            if v.span:
                coefficients[index[key_at[v.at]]] += side
            else:
                observed += side
        pool = [p for p in pool if sum(p[j]*a for j, a in coefficients.items()) == observed]
        report["constraints"].append(dict(
            head=head, coefficients=[coefficients[i] for i in range(len(keys))],
            observed=observed, remaining=len(pool)))
    report["survivors"] = len(pool)
    if not pool:
        report["status"] = "inconsistent"
    return Hypotheses(tracks, key_at, keys, pool, report)


def consolidate(space, pool, memory):
    """Publish only consensus, using each original description at most once."""
    if not pool:
        return memory, space.report
    tracks, key_at, keys = space.tracks, space.key_at, space.keys
    index = {k: i for i, k in enumerate(keys)}
    report = dict(space.report, survivors=len(pool), predictions=[], writes=[])
    counts = [sum(x > 0 for x in column) for column in zip(*pool)]
    report["positive"] = counts
    report["status"] = "resolved" if len(pool) == 1 else "ambiguous"
    pending = []
    for head, track in tracks.items():
        for v, side in track:
            if not v.span:
                continue
            key = key_at[v.at]
            j = index[key]
            sign = 1 if counts[j] == len(pool) else -1 if not counts[j] else 0
            facts = [w.at for w, y in track if not w.span and (not sign or y == side*sign)]
            report["predictions"].append(dict(claim=v.at, key=j, sign=sign, candidates=facts))
            if sign:
                pending.append((key, head, v.at, sign))

    # Order-independent final statistics. The sign was inferred for the
    # whole suffix, not for fragments shared with other hypotheses.
    for key, _, at, sign in sorted(pending):
        memory, changes = _update(memory, key, float(sign), whole_only=True)
        report["writes"].append(dict(claim=at, changes=changes))
    return memory, report


def reconstruct(visits, memory):
    space = prepare(visits)
    return consolidate(space, space.pool, memory)


@torch.no_grad()
def observe_predictive_stream(core, chunk, *, final=False):
    """Consume raw unpaired text. Atomically consolidate on finalization."""
    require_operator_learning(core)
    if not isinstance(chunk, str) or type(final) is not bool:
        raise TypeError("Expected text and a boolean final flag")
    live = getattr(core, "external_operator_stream", None)
    if live is not None and type(live) is not PredictiveSession:
        raise ValueError("Finish the current stream before switching modes")
    session = (replace(live, visits=live.visits.copy(), batches=[])
               if live else PredictiveSession(revise=False))
    before = getattr(core, "operator_memory", None)
    _, events = feed_text(session, core, chunk, final, before)
    batches = []
    if final:
        memory, report = reconstruct(session.visits, before)
        batches.append(report)
        if memory is not before:
            core.operator_memory = memory
        vars(core).pop("external_operator_stream", None)
    else:
        core.external_operator_stream = session
    return dict(clock=session.clock, final=final, events=events, batches=batches)
