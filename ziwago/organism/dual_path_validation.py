"""Offline paired trajectory validation using canonical handoff digests.

Callers supply independent, quiescent snapshots and cumulative work counters.
This is sampled evidence, not proof of full causal equivalence.
"""
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, Iterable

from ziwago.organism.trainer_handoff import data_sha256


@dataclass(frozen=True)
class Checkpoint:
    tick: int
    state: Any
    work: int = 0


def compare_trajectories(reference: Iterable[Checkpoint],
                         candidate: Iterable[Checkpoint]) -> dict:
    """Compare every supplied checkpoint, stopping at first mismatch.

    Work units must have the same externally defined meaning in both paths.
    Snapshots must not alias mutable live state across the two iterators.
    """
    missing = object()
    previous_tick = -1
    previous_work = (0, 0)
    count = 0
    first = None
    for a, b in zip_longest(reference, candidate, fillvalue=missing):
        if a is missing or b is missing:
            first = {"kind": "length_mismatch", "after_tick": previous_tick}
            break
        if any(type(x.tick) is not int or x.tick < 0 for x in (a, b)):
            raise ValueError("ticks must be nonnegative integers")
        if a.tick != b.tick:
            first = {"kind": "tick_mismatch", "reference_tick": a.tick,
                     "candidate_tick": b.tick}
            break
        if a.tick <= previous_tick:
            raise ValueError("ticks must strictly increase")
        work = (a.work, b.work)
        if any(type(w) is not int or w < p for w, p in zip(work, previous_work)):
            raise ValueError("work must be nonnegative and cumulative")
        if count == 0 and work != (0, 0):
            raise ValueError("initial checkpoint must have zero work")
        ah, bh = data_sha256(a.state), data_sha256(b.state)
        if ah != bh:
            first = {"kind": "state_mismatch", "tick": a.tick,
                     "reference_sha256": ah, "candidate_sha256": bh}
            break
        count += 1
        previous_tick, previous_work = a.tick, work
    matched = first is None and count >= 2
    if first is None and not matched:
        first = {"kind": "insufficient_checkpoints"}
    return {
        "sampled_states_match": matched,
        "matched_checkpoints": count,
        "last_matching_tick": previous_tick if count else None,
        "first_divergence": first,
        "reference_work": previous_work[0],
        "candidate_work": previous_work[1],
        "work_reduction_fraction": (
            1 - previous_work[1] / previous_work[0]
            if matched and previous_work[0] else None
        ),
        "diagnosis_only": True,
        "release_permitted": False,
    }
