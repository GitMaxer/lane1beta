"""Signed, prompt-local role traces on top of reciprocal retrieval.

Only structural words are interpreted. No object, property, answer token or
query template belongs to the operator. Associations are indexed by event.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .reciprocal import MIN_CYCLE
from .successor_trace import recall_successor

MIN_DRIVE = 0.50
INTERVENTIONS = ("none", "unsigned", "flat", "erase")
NEGATORS = frozenset(("not", "never"))
RELATIVES = frozenset(("that", "which", "who"))
COPULAS = frozenset(("is", "are", "was", "were"))
BOUNDARIES = frozenset(("but", "yet", "and", "or"))
STOPS = frozenset((".", ";", "!", "?"))


def scope_trace(pieces, positions, *, heads=None, effects=None):
    """Align a small English scope stack with *stored* content positions.

    The caller removes the terminal cue first. A relative followed by a
    copula binds its immediate antecedent. A comma or coordinated copula
    resumes the enclosing description. Unscoped events keep the reverse
    distribution. This intentionally does not parse arbitrary syntax.
    With an explicit effect map (even empty), disable literal negators.
    Learned spans consume their own tokens, including internal boundaries.
    """
    if any(not 0 <= p < len(pieces) or (i and p <= positions[i-1])
           for i,p in enumerate(positions)):
        raise ValueError("Unordered content events")
    if heads is not None and (len(heads) != len(positions) or any(not 0 <= h <= 1 for h in heads)):
        raise ValueError("Invalid head profile")
    anchor = None
    channel = {p: i for i,p in enumerate(positions)}
    words = [piece.strip().casefold() for piece in pieces]
    sign, owner = 1, None
    stack, events = [], []
    for p, word in enumerate(words):
        following = words[p+1] if p+1 < len(words) else None
        if effects is not None and p in effects:
            sign *= effects[p]
        elif word in STOPS:
            sign, owner = 1, None
            stack.clear()
            anchor = None
        elif word in RELATIVES and following in COPULAS:
            # Allow punctuation between the noun and relative marker.
            prev = p-2 if p and words[p-1] == "," else p-1
            if prev in channel:
                # Save the active head before the relative marker itself
                # can compete as a new head. Resume only on a real pop.
                parent = owner if stack or owner is not None else anchor
                stack.append((sign, parent))
                sign, owner = 1, channel[prev]
        elif word == "," and following not in RELATIVES:
            sign, owner = stack.pop() if stack else (1, None)
        elif word in BOUNDARIES:
            if stack and following in COPULAS:
                sign, owner = stack.pop()
            else:
                sign = 1
        elif effects is None and word in NEGATORS:
            sign = -sign
        if p in channel:
            if (heads is not None and not stack and word not in RELATIVES
                    and heads[channel[p]] >= .90):
                anchor, owner = channel[p], None
            events.append((sign, owner, len(stack)))
    return events


def signed_drive(values, signed_weights):
    """Read a Hebbian trace in the fourth-order polynomial feature space.

    The Gram form avoids constructing 64**4 features. Opposite writes to
    the same feature cancel. Erasing a negative write is a separate control.
    """
    if (values.ndim != 2 or values.shape[1] != 64 or signed_weights.shape != (len(values),)
            or not values.isfinite().all() or not signed_weights.isfinite().all()):
        raise ValueError("Invalid signed associations")
    kernel = (values @ values.T).pow(4)
    return (kernel @ signed_weights) / (kernel @ signed_weights.abs()).clamp_min(1e-12)


@torch.no_grad()
def revise_read(vectors, previous, report, events, intervention="none"):
    """Read after reverse competition, before a single temporal transmission."""
    if intervention not in INTERVENTIONS or len(events) != len(vectors)-1:
        raise ValueError("Invalid signed context")
    if any(s not in (-1, 1) or depth < 0 or (o is not None and not 0 <= o < j)
           for j,(s,o,depth) in enumerate(events)):
        raise ValueError("Invalid event scope")
    reverse = report["reverse"]
    readings = []
    trace = dict(intervention=intervention, before=report["selected_lag"],
                 reason="unchanged", readings=readings)
    report["signed"] = trace
    if len(reverse["addresses"]) != 1 or not reverse["votes"]:
        trace["reason"] = "no_candidates"
        return previous
    x = F.normalize(vectors.double(), dim=1)
    cue = reverse["addresses"][0]
    features, weights = [], []
    for vote in reverse["votes"]:
        j = cue + vote["lag"]
        polarity, scope, depth = events[j]
        affinity = vote["cycle"]
        if scope is not None and intervention != "flat":
            affinity = max(0., vote["alignment"]) * float(x[scope] @ x[-1])
        sign = polarity
        if intervention == "unsigned":
            sign = 1
        elif intervention == "erase" and sign < 0:
            sign = 0
        weight = sign * affinity if affinity >= MIN_CYCLE else 0.
        features.append(x[j])
        weights.append(weight)
        readings.append(dict(lag=vote["lag"], polarity=polarity, scope=scope, depth=depth,
                             affinity=affinity, weight=weight))

    drive = signed_drive(torch.stack(features), x.new_tensor(weights))
    selected = None
    for entry, strength in zip(readings, drive.tolist(), strict=True):
        entry["drive"] = strength
        if selected is None and entry["weight"] > 0 and strength >= MIN_DRIVE:
            selected = entry["lag"]
    if selected is None:
        # Never reinstate a rejected property via the old first-match fallback.
        # Native generation remains free to answer. There is no vocabulary veto.
        trace["reason"] = "no_support"
        report.update(selected_lag=None, selection="signed", status="no_support")
        return None
    if selected == trace["before"]:
        return previous
    trace["reason"] = "reassigned"
    report.update(selected_lag=selected, selection="signed", status="recalled")
    return recall_successor(vectors, lag=selected)[0]
