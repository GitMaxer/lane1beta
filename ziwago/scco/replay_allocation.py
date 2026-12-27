"""Wave48: bounded, demand-proportional fresh/carried replay allocation.

Only addressed native credit receipts count toward demand. An old receipt
without an opt-in admission epoch is conservatively carried, not relabeled.
This is queue allocation, not synaptic engram identity or learned recall.
"""
from collections import defaultdict
import math

from .replay_balance import event_identity
from .replay_resilience import _priority


def _epoch(value):
    try:
        valid = (type(value) in (int, float) and math.isfinite(value)
                 and (value == -1 or value >= 0))
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("invalid replay awake epoch")
    return value


def awake_epoch(phase_events):
    """Native transition timestamp, stable while that transition is retained.

    Missing history is unknown (-1); do not infer a wake epoch from an index."""
    for row in reversed(phase_events):
        if (row.get("event") == "transition" and row.get("to") == "awake"
                and row.get("from") != "awake"):
            value = _epoch(row.get("time_ms"))
            if value < 0:
                raise ValueError("invalid native wake timestamp")
            return value
    return -1


def _cohorts(pool, epoch):
    epoch = _epoch(epoch)
    events = [event_identity(r) for r in pool]
    groups = defaultdict(list)
    fresh = set()
    for i, (row, event) in enumerate(zip(pool, events)):
        if isinstance(row, dict) and "allocation_awake_epoch" in row:
            recorded = _epoch(row["allocation_awake_epoch"])
            if recorded > epoch:
                raise ValueError("replay receipt epoch is in the future")
            if event is not None and recorded == epoch:
                fresh.add(event)
        if event is not None:
            groups[event].append(i)
    return events, groups, fresh


def allocation_coverage(queue, epoch):
    """Event cohorts at this awake epoch; missing metadata stays carried."""
    _, groups, fresh = _cohorts(queue, epoch)
    return {"awake_epoch": epoch, "fresh_events": len(fresh),
            "carried_events": len(groups) - len(fresh)}


def plan_allocation(queue, incoming, capacity, epoch):
    """Plan survivor indices in original order with hard capacity and diversity.

    During distinct-event overflow, reserve both cohorts when feasible:
    ceil(capacity * fresh / distinct), bounded by cohort demand and at least
    one slot per cohort. Rank original priority/newest within a cohort.
    A mixed event belongs to fresh; keep a fresh representative so later
    admissions don't silently reclassify it. Duplicate and legacy receipts
    can occupy only surplus slots. Capacity one cannot protect both cohorts.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("replay capacity must be a positive integer")
    pool = [*queue, incoming]
    priorities = [_priority(row) for row in pool]
    epoch = _epoch(epoch)
    if "allocation_awake_epoch" not in incoming or _epoch(incoming["allocation_awake_epoch"]) != epoch:
        raise ValueError("incoming replay receipt requires the current awake epoch")
    events, groups, fresh = _cohorts(pool, epoch)
    carried = set(groups) - fresh
    legacy = [i for i, event in enumerate(events) if event is None]
    rank = lambda i: (-priorities[i], -i)
    # Cohort membership must survive representative selection on overflow.
    for event, indices in groups.items():
        indices.sort(key=lambda i: (pool[i].get("allocation_awake_epoch") != epoch
                                    if event in fresh else False, *rank(i)))
    reserved = len(groups) > capacity and capacity >= 2 and bool(fresh and carried)
    quota = None
    if len(pool) <= capacity:
        kept = list(range(len(pool)))
    elif reserved:
        total = len(groups)
        share = (capacity * len(fresh) + total - 1) // total
        quota = min(min(len(fresh), capacity - 1),
                    max(max(1, capacity - len(carried)), share))
        new = sorted((groups[e][0] for e in fresh), key=rank)[:quota]
        old = sorted((groups[e][0] for e in carried), key=rank)[:capacity-quota]
        kept = sorted(new + old)
    else:
        ranked = sorted((n, *rank(i), i) for indices in groups.values()
                        for n, i in enumerate(indices))
        chosen = [i for _, _, _, i in ranked[:capacity]]
        remaining = capacity - len(chosen)
        if remaining:
            chosen.extend(legacy[-remaining:])
        kept = sorted(chosen)
    kept_set = set(kept)
    prev, possible = set(events[:-1]) - {None}, set(groups)
    after = {events[i] for i in kept} - {None}
    evicted = [i for i in range(len(queue)) if i not in kept_set]
    return kept, {
        "incoming_admitted": len(queue) in kept_set,
        "incoming_located": events[-1] is not None,
        "evicted_existing": len(evicted),
        "evicted_legacy": sum(events[i] is None for i in evicted),
        "distinct_events_before": len(prev),
        "distinct_events_in_pool": len(possible),
        "distinct_events_after": len(after),
        "lost_preexisting_events": len(prev - after),
        "unrepresented_pool_events": len(possible - after),
        "records_after": len(kept),
        "allocation": {
            "awake_epoch": epoch, "reservation_applied": reserved,
            "both_cohorts_infeasible": capacity == 1 and bool(fresh and carried),
            "fresh_candidates": len(fresh), "carried_candidates": len(carried),
            "fresh_kept": len(after & fresh), "carried_kept": len(after & carried),
            "unrepresented_fresh": len(fresh - after),
            "unrepresented_carried": len(carried - after),
            "fresh_quota": quota,
        },
    }
