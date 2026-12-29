"""Online induction of signed operators from paired, single-factor observations.

Only short intervening BPE spans and their prediction statistics persist.
The two reports must refer to the same stable, mutually exclusive attribute.
No answer token, polarity annotation or question is an input to plasticity.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .multiscale import MIN_ENERGY, _validate_basis
from .reciprocal import MIN_KEY, _positions

CAPACITY = 128
MAX_SPAN = 3
MIN_SUPPORT = 3
MIN_CONFIDENCE = 0.65
HORIZON = 8


def validated_index(state):
    """List order is oldest to newest. Keep snapshots data-only and portable."""
    if state is None:
        return {}
    if (not isinstance(state, dict) or set(state) != {"version", "rows"}
            or type(state["version"]) is not int or state["version"] != 1
            or not isinstance(state.get("rows"), list) or len(state["rows"]) > CAPACITY):
        raise ValueError("Invalid operator memory")
    rows = {}
    for entry in state["rows"]:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("Invalid operator entry")
        ids, n, weight = entry
        if (not isinstance(ids, list) or not 1 <= len(ids) <= MAX_SPAN
                or any(type(i) is not int or not 0 <= i < 50257 for i in ids)
                or tuple(ids) in rows or type(n) is not int or n < 1
                or type(weight) is not float or not -1 <= weight <= 1):
            raise ValueError("Invalid operator statistics")
        rows[tuple(ids)] = n, weight
    return rows


def _update(state, span, agreement, *, whole_only=False):
    """One local prediction error per distinct fragment per observation."""
    rows = validated_index(state)
    changes = []
    sizes = (len(span),) if whole_only else range(1, MAX_SPAN+1)
    for size in sizes:
        keys = (tuple(span[i:i+size]) for i in range(len(span)-size+1))
        for key in dict.fromkeys(keys):
            n, previous = rows.pop(key, (0, 0.))
            error = agreement - previous
            weight = previous + error / min(n+1, HORIZON)
            rows[key] = (n+1, weight)
            changes.append(dict(ids=list(key), support=n+1, error=error, weight=weight))
    retained = list(rows.items())[-CAPACITY:]
    return dict(version=1, rows=[[list(k), n, w] for k,(n,w) in retained]), changes


def recognize(state, ids):
    """Read closed, reliable spans, longest first at each prefix position.

    A fragment always observed inside a longer reliable phrase cannot fire
    on its own. Shared, contradictory fragments usually fail confidence.
    """
    firm = {k:v for k,v in validated_index(state).items()
            if v[0] >= MIN_SUPPORT and abs(v[1]) >= MIN_CONFIDENCE}
    active = dict(firm)
    for k,(count, _) in firm.items():
        for fragment in (k[1:], k[:-1]):
            if fragment in firm and firm[fragment][0] == count:
                active.pop(fragment, None)
    matches, effects = [], {}
    p = 0
    while p < len(ids):
        for length in range(min(MAX_SPAN, len(ids)-p), 0, -1):
            key = tuple(ids[p:p+length])
            if key not in active:
                continue
            n, weight = active[key]
            matches.append(dict(start=p, ids=list(key), support=n, weight=weight))
            effects.update(dict.fromkeys(range(p, p+length), 1))
            p += length
            effects[p-1] = int(math.copysign(1, weight))
            break
        else:
            p += 1
    return effects, matches


def _observation(core, ids):
    """Find a single head and a terminal attribute on a calibrated axis."""
    basis, context = core.multiscale_basis, core.reciprocal_context
    _validate_basis(basis)
    if (context.shape != (64,) or not context.isfinite().all()
            or abs(float(context.norm())-1) > 1e-8):
        raise ValueError("Invalid head calibration")
    pos = _positions(core, ids)
    if (len(pos) < 2 or len(ids) > 32
            or any(core.decode_token(t).strip() in (".", ",", ";", "!", ":") for t in ids[:-1])):
        return None
    # Avoid filling the persistent sensory cache from an unverified example.
    x = torch.stack([core.vsa_encoder.project_token_to_cortex(i) for i in ids]).double()
    if not x.isfinite().all() or (x.norm(dim=1) < 1e-12).any():
        raise ValueError("Invalid sensory observation")
    x = F.normalize(x, dim=1)
    heads = [i for i in pos[:-1] if float(x[i+1] @ context.to(x)) >= MIN_KEY]
    scores = x @ basis.to(x).T
    attributes = [i for i in pos if float(scores[i].square().sum()) >= MIN_ENERGY]
    if (heads != pos[:1] or attributes != pos[-1:] or pos[-1] < pos[0]+2
            or len(ids) > pos[-1]+2 or not all(core.decode_token(t).strip() == "."
                                              for t in ids[pos[-1]+1:])):
        return None
    return ids[pos[0]], ids[pos[0]+2:pos[-1]], F.normalize(scores[pos[-1]], dim=0)


def require_operator_learning(core):
    if (getattr(core, "_evaluation_depth", 0) or not core.learning_enabled
            or not core.online_learning_enabled
            or not getattr(core, "external_online_learning_allowed", False)):
        raise RuntimeError("Operator learning is disabled")


@torch.no_grad()
def observe_pair(core, statement, observation):
    """Learn only on the explicit training channel. Never called by generation."""
    require_operator_learning(core)
    if any(not isinstance(s, str) or len(s) > 256 or "?" in s for s in (statement, observation)):
        raise ValueError("Expected two short statements")
    a, b = [core.encode_text(s) for s in (statement, observation)]
    receipt = dict(statement_ids=a, observation_ids=b)
    first, second = _observation(core, a), _observation(core, b)
    if not first or not second or not first[1] or second[1] or first[0] != second[0]:
        return dict(receipt, status="unaligned")
    agreement = float(first[2] @ second[2])
    if abs(agreement) < MIN_KEY:
        return dict(receipt, status="ambiguous", agreement=agreement)
    state, changes = _update(getattr(core, "operator_memory", None), first[1],
                             math.copysign(1., agreement))
    core.operator_memory = state
    return dict(receipt, status="updated", agreement=agreement, changes=changes)
