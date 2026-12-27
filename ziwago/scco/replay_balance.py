"""Wave44: event-addressed scheduling, not a new weight update rule.

A locator identifies a queued training event, not the provenance of tags on
shared synapses. Old/malformed receipts remain queued for the legacy policy.
"""
import math

MAX_CAPTURES_PER_EVENT = 2


def finite_nonnegative(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def event_identity(entry):
    """Return a consistent scored event ID or None; never infer missing IDs."""
    r = entry.get("learning_receipt") if isinstance(entry, dict) else None
    if not isinstance(r, dict) or r.get("loss_status") != "scored":
        return None
    event, pair = r.get("event_id"), r.get("pair_id")
    loss = r.get("loss")
    if (not all(isinstance(s, str) and s.strip() for s in (event, pair))
            or not finite_nonnegative(loss)):
        return None
    pos, offset, absolute, token = (r.get(k) for k in (
        "target_position", "window_offset", "event_position", "target_token_id"))
    if (any(type(v) is not int or v < 0 for v in (pos, offset, absolute, token))
            or absolute != offset + pos):
        return None
    prefix = r.get("prefix_ids")
    if (not isinstance(prefix, (tuple, list)) or len(prefix) != pos
            or any(type(v) is not int or v < 0 for v in prefix)):
        return None
    return event


def balanced_order(queue, event_counts):
    """Fewest successful captures first, then original priority and FIFO.

    A quota counts physical positive transfers in this NREM bout, not scans.
    Never mutate priorities, queue, or counts; never discard deferred items.
    """
    if not isinstance(event_counts, dict) or any(
            not isinstance(k, str) or not k.strip() or type(v) is not int
            or not 0 <= v <= MAX_CAPTURES_PER_EVENT for k, v in event_counts.items()):
        raise ValueError("invalid balanced replay counts")
    eligible = []
    missing = deferred = 0
    for i, entry in enumerate(queue):
        priority = entry.get("priority") if isinstance(entry, dict) else None
        if not finite_nonnegative(priority):
            raise ValueError("replay priority must be finite and nonnegative")
        event = event_identity(entry)
        if event is None:
            missing += 1
        elif event_counts.get(event, 0) >= MAX_CAPTURES_PER_EVENT:
            deferred += 1
        else:
            eligible.append((event_counts.get(event, 0), -priority, i))
    order = [i for _, _, i in sorted(eligible)]
    return order, {"eligible_records": len(order), "legacy_or_invalid_receipts": missing,
                   "quota_deferred_records": deferred}


def nrem_bout_marker(phase_events):
    """Actual NREM entry, including externally requested sleep.

    Repeated requests while already asleep do not reset the capture quota.
    A restored legacy NREM without a transition record has marker None.
    This is only an index into the supplied history, not a persistent ID.
    """
    for index in range(len(phase_events) - 1, -1, -1):
        event = phase_events[index]
        if (event.get("event") == "transition" and event.get("to") == "nrem"
                and event.get("from") != "nrem"):
            return index
    return None
