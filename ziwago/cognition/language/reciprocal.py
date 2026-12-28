"""Occurrence-local reverse competition for Flat's delayed sensory associations.

An occurrence, not a token type, has an owner distribution. Its values come
from the prefix alone. The terminal cue is used only to test a round trip.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .multiscale import MAX_LAG, MIN_ENERGY, recall_multiscale
from .successor_trace import WINDOW, recall_successor, transmit_successor

HEAD_GAIN = 12.0
CONTACT_GAIN = 14.0
MIN_CYCLE = 0.80
MIN_KEY = 0.90
INTERVENTIONS = ("none", "shift", "past_only")


def _positions(core, ids):
    # The native filter decides membership independently for each BPE type.
    content = set(core.clause_content_ids(ids))
    return [i for i, t in enumerate(ids) if t in content]


@torch.no_grad()
def fit_head_context(core, train_prompts):
    """Mean sensory successor of a repeated cue in aligned training scenes.

    The repeated key is the last content event. Only its earlier occurrence
    can write. No response, word list or evaluation examples are needed.
    """
    context = []
    for prompt in train_prompts:
        ids = core.encode_text(prompt)
        pos = _positions(core, ids)
        if not pos:
            raise ValueError("Empty head calibration")
        matches = [p for p in pos[:-1] if ids[p] == ids[pos[-1]] and p+1 < pos[-1]]
        if len(matches) != 1:
            raise ValueError("Need one unambiguous earlier key per training prompt")
        context.append(core.get_vec64(ids[matches[0]+1]).cpu().double())
    if not context:
        raise ValueError("Missing head calibration")
    x = torch.stack(context)
    if (x.ndim != 2 or x.shape[1] != 64 or not x.isfinite().all()
            or (x.norm(dim=1) < 1e-12).any()):
        raise ValueError("Invalid head contexts")
    mean = F.normalize(x, dim=1).mean(dim=0)
    if mean.norm() < 1e-8:
        raise ValueError("Incoherent head contexts")
    return F.normalize(mean, dim=0)


def _reverse(x, heads, joined, j, intervention):
    """Distribution over preceding heads + one local right-hand competitor.

    x excludes the cue. Neither the requested owner nor the forward lag is
    an argument. Right contact competes less after a direct head marker.
    """
    left = max(0, j-MAX_LAG)
    owners = list(range(left, j))
    logits = [HEAD_GAIN*heads[i] - (j-i-1) for i in owners]
    if intervention != "past_only" and j+1 < len(x) and joined[j]:
        owners.append(j+1)
        logits.append(CONTACT_GAIN*(1-heads[j-1]))
    p = x.new_tensor(logits).softmax(0)
    # Intervention changes values only. Keys, logits and probabilities stay fixed.
    values = x.roll(1, dims=0) if intervention == "shift" else x
    return p @ values[owners], owners[int(p.argmax())], float(p.max())


@torch.no_grad()
def recall_reciprocal(vectors, basis, heads, joined, *, intervention="none"):
    """Keep the original forward predictions. Verify plausible occurrences.

    heads and joined describe the prefix, in content-event coordinates.
    With ambiguous addressing or no closed cycle the old read is preserved.
    """
    if intervention not in INTERVENTIONS:
        raise ValueError("Unknown reciprocal intervention")
    base, report = recall_multiscale(vectors, basis)
    n = len(vectors)-1
    if (len(heads) != n or len(joined) != n or any(type(v) is not bool for v in joined)
            or any(not 0 <= v <= 1 for v in heads) or joined[-1] or heads[-1] != 0):
        raise ValueError("Invalid prefix context")
    x = F.normalize(vectors.double(), dim=1)
    addresses = torch.nonzero(x[:-1] @ x[-1] >= MIN_KEY).flatten().tolist()
    votes = []
    evidence = dict(intervention=intervention, heads=heads, joined=joined, addresses=addresses,
                    before=report["selected_lag"], votes=votes, reason="ambiguous_key")
    report["reverse"] = evidence
    if len(addresses) != 1:
        evidence["reason"] = "ambiguous_key" if addresses else "missing_key"
        return base, report

    i = addresses[0]
    winner = None
    for step in report["scales"]:
        lag = step["lag"]
        j = i + lag
        if j >= n or step["energy"] is None or step["energy"] < MIN_ENERGY:
            continue
        # The forward read must actually represent this occurrence.
        direction = base if lag == evidence["before"] else recall_successor(vectors, lag=lag)[0]
        alignment = float(F.normalize(direction.double(), dim=0) @ x[j])
        back, owner, mass = _reverse(x[:-1], heads, joined, j, intervention)
        similarity = float(back @ x[-1])
        cycle = max(0., alignment) * similarity
        votes.append(dict(lag=lag, owner=owner, mass=mass, alignment=alignment,
                          similarity=similarity, cycle=cycle))
        if cycle >= MIN_CYCLE and winner is None:
            winner = (lag, direction)
    if winner is None:
        evidence["reason"] = "no_cycle"
        return base, report
    lag, direction = winner
    evidence["reason"] = "confirmed" if lag == evidence["before"] else "reassigned"
    report.update(selected_lag=lag, selection="reciprocal", status="recalled")
    return direction, report


@torch.no_grad()
def reciprocal_query(core, prompt_ids, native, *, intervention="none", signed_mode=None):
    positions = _positions(core, prompt_ids)
    report = dict(content_count=len(positions), truncated=max(0, len(positions)-WINDOW),
                  shift_values=False)
    if len(positions) < 3:
        return native, dict(report, status="short", selected_lag=None, scales=[])
    context = getattr(core, "reciprocal_context", None)
    if (not isinstance(context, torch.Tensor) or context.shape != (64,)
            or context.dtype != torch.float64 or not context.isfinite().all()
            or abs(float(context.norm())-1) > 1e-8):
        raise ValueError("A calibrated reciprocal_context is required")
    pos = positions[-WINDOW:]
    vectors = torch.stack([core.get_vec64(prompt_ids[p]) for p in pos])
    # Never use the final cue, even as the follower of the last stored event.
    following = torch.stack([core.get_vec64(prompt_ids[p+1]) for p in pos[:-2]])
    if not following.isfinite().all():
        raise ValueError("Invalid context vectors")
    u = F.normalize(following.double(), dim=1)
    heads = (u @ context.to(u)).clamp(0, 1).square().tolist() + [0.]
    joined = [b == a+1 for a,b in zip(pos[:-2], pos[1:-1], strict=True)] + [False]
    recalled, details = recall_reciprocal(
        vectors, getattr(core, "multiscale_basis", None), heads, joined,
        intervention=intervention)
    report.update(details)
    if signed_mode is not None:
        from .signed import revise_read, scope_trace
        # Both views share the same 64-event window and exclude the final cue.
        pieces = [core.decode_token(t) for t in prompt_ids[pos[0]:pos[-1]]]
        resume = signed_mode in ("resume", "induced")
        effects = None
        if signed_mode == "induced":
            from .operator_memory import recognize
            effects, report["operators"] = recognize(
                getattr(core, "operator_memory", None), prompt_ids[pos[0]:pos[-1]])
        events = scope_trace(pieces, [p-pos[0] for p in pos[:-1]],
                             heads=heads if resume else None, effects=effects)
        if resume:
            signed_mode = "none"
        recalled = revise_read(vectors, recalled, report, events, signed_mode)
        if resume:
            report["signed"]["resume"] = True
    if recalled is None:
        return native, report
    return transmit_successor(core, recalled, native, report)
