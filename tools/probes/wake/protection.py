"""Interference checks for the disposable, full-vocabulary wake experiment."""
from __future__ import annotations

from copy import copy
from dataclasses import asdict, replace
from unittest.mock import patch

import torch

from tools.probes.swr.run import measure
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.trainer_handoff import data_sha256
from .consolidate import consolidate


def recombine(train):
    """Reuse only training nouns, placing each in the opposite template."""
    if len(train) != 8 or any(q.split != "train" for q in train):
        raise ValueError("expected the eight training questions")
    groups = [[q for q in train if q.pair.endswith(f"-{i}")] for i in range(2)]
    nouns = [{q.prompt.split()[1+i] for q in group} for i, group in enumerate(groups)]
    if not all(len(g) == 4 for g in groups) or len(nouns[0] | nouns[1]) != 4:
        raise ValueError("ambiguous training templates")
    result = []
    for i, group in enumerate(groups):
        for q in group:
            for noun in sorted(nouns[1-i]):
                words = q.prompt.split()
                words[1+i] = noun
                result.append(replace(q, prompt=" ".join(words), key=f"{q.key}-{noun}",
                                      pair=f"{q.pair}-{noun}", contrast="recombined"))
    return result


def observe_successes(runtime, cases, ids, name, emit):
    """Observe genuine free decisions. An incorrect word or STOP supplies no constraint."""
    if not cases or len({q.key for q in cases}) != len(cases) or any(q.split != "train" for q in cases):
        raise ValueError("heldout protection cue")
    c = runtime.core_organism
    original = c._language_token_distribution
    seen, pairs = [], {}

    def observe(*args, **kwargs):
        out = original(*args, **kwargs)
        loop = c.spiking_language_loop
        seen.append(loop.decoder_input(loop.last_features).detach().clone())
        return out

    def capture(stage, **panel):
        pos = 0
        for q in cases:
            row = panel["rows"][q.key]
            n = row["decision_count"]
            x = seen[pos:pos+n]
            pos += n
            if len(x) != n or [data_sha256(v) for v in x] != [p["feature_sha256"] for p in row["full_rank"]]:
                raise RuntimeError("unmatched free protection features")
            if row["exact_eos"] and all(p["margin"] > 0 for p in row["full_rank"]):
                pairs[q.key] = (torch.stack(x), tuple(row["decision_ids"]))
        if pos != len(seen):
            raise RuntimeError("extra free observation")
        emit("protection", **panel, cases=[asdict(q) for q in cases], admitted=list(pairs),
             digest=data_sha256(pairs))

    with patch.object(c, "_language_token_distribution", observe):
        measure(runtime, cases, ids, name, capture)
    return pairs


def score(w, x, labels):
    """Use native single-vector FP32 arithmetic, including all untouched rivals."""
    gaps, rivals = [], []
    for row, y in zip(x, labels):
        logits = row @ w
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite full-vocabulary read")
        gold = logits[y].clone()
        logits[y] = -torch.inf
        rival = int(logits.argmax())
        gaps.append(float(gold-logits[rival]))
        rivals.append(rival)
    return gaps, rivals


def project(w, proposal, cols, x, labels, floors, *, sweeps=256):
    """Cyclic projections on score half-spaces and the original movement ball.

    A row corrects its strongest violating competitor. Frozen competitors
    have zero degrees of freedom, so only the gold column can move then.
    Return no update on exhaustion or failed full-width recertification.
    """
    if (w.shape != proposal.shape or w.ndim != 2 or w.device.type != "cpu"
            or w.dtype != torch.float32 or w.dtype != proposal.dtype
            or not len(x) or len(x) != len(labels) or len(labels) != len(floors)
            or x.shape != (len(labels), w.shape[0]) or x.dtype != w.dtype
            or not cols or len(set(cols)) != len(cols) or not set(labels).issubset(cols)
            or min(cols) < 0 or max(cols) >= w.shape[1] or not torch.isfinite(x).all()
            or not torch.isfinite(torch.tensor(floors)).all() or min(floors) < 0):
        raise ValueError("invalid protection geometry")
    fixed = torch.ones(w.shape[1], dtype=torch.bool)
    fixed[cols] = False
    if not torch.equal(proposal[:, fixed], w[:, fixed]) or not torch.isfinite(proposal).all():
        raise ValueError("invalid proposal or frozen write")
    threshold = torch.tensor(floors, dtype=torch.float64)
    xx = x.double()
    norms = xx.square().sum(1)
    if (norms <= 1e-12).any():
        raise ValueError("empty physical cue")
    old = w[:, cols].double()
    current = proposal[:, cols].double()
    budget = float((current-old).norm())
    target = [cols.index(t) for t in labels]
    frozen = torch.full((len(x),), -torch.inf, dtype=torch.float64)
    if fixed.any():
        for i, v in enumerate(x):
            frozen[i] = (v @ w)[fixed].max()
    # Reserve numerical slack only for violated proposals.
    initial, _ = score(proposal, x, labels)
    if all(m >= f for m, f in zip(initial, floors)):
        return proposal, 0
    if not budget:
        return None, 0
    for step in range(1, sweeps+1):
        for i, y in enumerate(target):
            logits = xx[i] @ current
            gold = logits[y].clone()
            logits[y] = -torch.inf
            j = int(logits.argmax())
            active = logits[j] >= frozen[i]
            deficit = threshold[i] + 1e-4 - (gold - max(logits[j], frozen[i]))
            if deficit > 0:
                move = xx[i] * (deficit / (norms[i] * (2 if active else 1)))
                current[:, y] += move
                if active:
                    current[:, j] -= move
        delta = current-old
        current = old + delta * min(1., budget / max(float(delta.norm()), 1e-12))
        z = xx @ current
        gold = z[range(len(x)), target]
        z[range(len(x)), target] = -torch.inf
        if (gold - torch.maximum(z.amax(1), frozen) >= threshold+1e-5).all():
            candidate = w.clone()
            candidate[:, cols] = current.float()
            gaps, _ = score(candidate, x, labels)
            if (all(m >= f for m, f in zip(gaps, floors))
                    and float((candidate[:, cols].double()-old).norm()) <= budget+1e-5):
                return candidate, step
    return None, sweeps


def floor_for(source, pos, before, proposal):
    """Keep earlier positive evidence and part of the last-state restoration."""
    if source in ("cross", "preview"):
        return max(.5*before, .35 if pos == 0 else .5)
    return max(0., .5*before, .5*proposal if source == "last" else 0.)


@torch.no_grad()
def protected_fit(loop, banks, replay, extras, *, daytime=False):
    require_quiescent_prediction_credit(loop, "conflict protection")
    if set(extras) not in ({"cross"}, {"cross", "preview"}):
        raise ValueError("unrecognized protection source")
    w = loop.w_projector
    # The original candidate never touches the live owner before certification.
    detached = copy(loop)
    detached.w_projector = w.clone()
    fit = consolidate(detached, banks, replay, "day" if daytime else "multi")
    proposal, cols = detached.w_projector, fit["columns"]
    rows = []
    for name, bank in [*zip(("first", "middle", "last"), banks), *extras.items()]:
        for key, (x, y) in bank.items():
            if len(x) != 2 or len(y) != 2 or not set(y).issubset(cols):
                raise ValueError("invalid protected pair")
            for pos in (0, 1):
                rows.append((name, key, pos, x[pos], y[pos]))
    xx = torch.stack([r[3] for r in rows])
    labels = [r[4] for r in rows]
    original, _ = score(w, xx, labels)
    proposed, rivals = score(proposal, xx, labels)
    entries, indices = [], []
    for i, (name, key, pos, v, target) in enumerate(rows):
        if name in extras and original[i] <= 0:
            raise RuntimeError("protection evidence changed before fitting")
        floor = floor_for(name, pos, original[i], proposed[i])
        if floor > 0:
            indices.append(i)
        entries.append(dict(source=name, key=key, position=pos, target=target,
                            feature=data_sha256(v), before=original[i], proposed=proposed[i],
                            rival=rivals[i], floor=floor))
    chosen, steps = project(w, proposal, cols, xx[indices], [labels[i] for i in indices],
                            [entries[i]["floor"] for i in indices])
    final = w if chosen is None else chosen
    movement = float((final[:, cols]-w[:, cols]).norm())
    if (loop.w_projector is not w or data_sha256(w) != fit["before"]
            or movement > fit["movement"]+1e-5):
        raise RuntimeError("owner changed or movement exceeded proposal")
    saved = w[:, cols]
    frozen = torch.ones(w.size(1), dtype=torch.bool)
    frozen[cols] = False
    try:
        if movement:
            w[:, cols] = final[:, cols]
        if not torch.equal(w, final) or data_sha256(w[:, frozen]) != fit["frozen_before"]:
            raise RuntimeError("inexact installed update")
        installed, _ = score(w, xx, labels)
        for i, receipt in enumerate(entries):
            receipt["installed"] = installed[i]
            if chosen is not None and receipt["floor"] > 0 and installed[i] < receipt["floor"]:
                raise RuntimeError("lost a protected constraint")
    except BaseException:
        if movement:
            w[:, cols] = saved
        raise
    return dict(proposal=fit, checks=entries, steps=steps, after=data_sha256(w),
                movement=movement, skip="no_certified_step" if chosen is None else fit["skip"])
