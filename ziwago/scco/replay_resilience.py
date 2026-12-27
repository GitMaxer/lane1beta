"""Wave45: preserve addressed event diversity at admission; bound retries.

Queue entries are native cortical credit receipts, not proof of distinct
synaptic engrams. This module plans indices only; it never edits credit,
weights, queue order, or event identifiers.
"""
from collections import Counter, defaultdict
import math

from .replay_balance import balanced_order, event_identity


def _priority(item):
    value = item.get("priority") if isinstance(item, dict) else None
    if type(value) not in (int, float):
        raise ValueError("replay priority must be finite and nonnegative")
    try:
        valid = math.isfinite(value) and value >= 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("replay priority must be finite and nonnegative")
    return value


def queue_coverage(queue):
    """Receipt-level coverage, not learned-memory retention."""
    events = Counter(event_identity(item) for item in queue)
    legacy = events.pop(None, 0)
    return {
        "records": len(queue),
        "located_records": len(queue) - legacy,
        "distinct_events": len(events),
        "legacy_or_invalid_records": legacy,
        "largest_event_records": max(events.values(), default=0),
    }


def plan_admission(queue, incoming, capacity):
    """Return survivor indices into [*queue, incoming] and exact counters.

    On overflow, each valid addressed event gets one opportunity before any
    event gets a second slot. Within each event, original priority then
    newest tie-break choose representatives. Across events, each rank uses
    the same tie-break. Legacy/invalid receipts fill only leftover slots
    (newest first, as in FIFO). Below capacity nothing is evicted. Survivors
    keep their original relative order, including the incoming tail.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("replay capacity must be a positive integer")
    pool = [*queue, incoming]
    priorities = [_priority(item) for item in pool]
    events = [event_identity(item) for item in pool]
    groups = defaultdict(list)
    legacy = []
    for i, event in enumerate(events):
        if event is None:
            legacy.append(i)
        else:
            groups[event].append(i)

    if len(pool) <= capacity:
        kept = list(range(len(pool)))
    else:
        ranked = []
        for indices in groups.values():
            indices.sort(key=lambda i: (-priorities[i], -i))
            ranked.extend((rank, -priorities[i], -i, i)
                          for rank, i in enumerate(indices))
        ranked.sort()
        chosen = [i for _, _, _, i in ranked[:capacity]]
        remaining = capacity - len(chosen)
        if remaining:
            chosen.extend(legacy[-remaining:])
        kept = sorted(chosen)

    kept_set = set(kept)
    prev, possible = set(events[:-1]) - {None}, set(events) - {None}
    after = {events[i] for i in kept} - {None}
    evicted = [i for i in range(len(queue)) if i not in kept_set]
    admitted = len(queue) in kept_set
    return kept, {
        "incoming_admitted": admitted,
        "incoming_located": events[-1] is not None,
        "evicted_existing": len(evicted),
        "evicted_legacy": sum(events[i] is None for i in evicted),
        "distinct_events_before": len(prev),
        "distinct_events_in_pool": len(possible),
        "distinct_events_after": len(after),
        "lost_preexisting_events": len(prev - after),
        "unrepresented_pool_events": len(possible - after),
        "records_after": len(kept),
    }


def resilient_order(queue, event_counts, defer_event=None):
    """One eligible scan of cooldown after zero actual transfer.

    Wave44's quota and priority retain their meaning. The failed event is
    temporarily omitted (without changing the queue or quota); if no other
    event is ready, this scan may be empty. The caller consumes cooldown
    after the scan, so the failed event is eligible again next scan.
    """
    if defer_event is not None and (not isinstance(defer_event, str) or not defer_event.strip()):
        raise ValueError("invalid replay cooldown event")
    order, stats = balanced_order(queue, event_counts)
    filtered = [i for i in order if event_identity(queue[i]) != defer_event]
    return filtered, {**stats, "retry_deferred_records": len(order) - len(filtered)}
