"""Source-aware clarification over competing binary operator assignments.

Only replies grounded in two plain observations update the persistent
profile. Unverified answers affect the joint posterior for one session.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, zip_longest
import math

import numpy as np
import torch

from .clarification import Plan, Transcript, build_plan
from .operator_memory import require_operator_learning
from .operator_stream import feed_text
from .predictive import Hypotheses, consolidate, prepare

MAX_SOURCES = 8
MAX_PROFILES = 32
WINDOW = 16
MAX_TURNS = 64
CONFIDENCE = .99


def _identifier(name):
    return type(name) is str and 0 < len(name) <= 64 and name.isprintable() and name == name.strip()


def profiles(state):
    """Validate a bounded, data-only snapshot. Recency order is explicit."""
    if state is None:
        return {}
    if (type(state) is not dict or set(state) != {"version", "rows"} or
            type(state["version"]) is not int or state["version"] != 1 or
            type(state["rows"]) is not list or len(state["rows"]) > MAX_PROFILES):
        raise ValueError("Invalid source trust table")
    result = {}
    for row in state["rows"]:
        if type(row) is not list or len(row) != 2:
            raise ValueError("Invalid source trust row")
        name, checks = row
        if (not _identifier(name) or name in result or type(checks) is not list or
                not 1 <= len(checks) <= WINDOW or any(type(x) is not bool for x in checks)):
            raise ValueError("Invalid source evidence")
        result[name] = tuple(checks)
    return result


class TrustTranscript(Transcript):
    pass


@dataclass(frozen=True)
class Session:
    space: Hypotheses
    plan: Plan
    texts: dict
    sources: tuple
    budget: int
    controls: tuple
    outcomes: np.ndarray
    checks: dict
    previous: dict | None
    memory: dict | None
    history: tuple = ()
    pending: dict | None = None


def _controls(space):
    # Truth follows from the observed axis alone, even if all signs change.
    groups = [[], []]
    for track in space.tracks.values():
        facts = [(v.at, side) for v, side in track if not v.span]
        for (i, a), (j, b) in combinations(facts, 2):
            groups[int(a == b)].append((i, j, a == b))
    return tuple(q for pair in zip_longest(*groups) for q in pair if q)


def _outcomes(plan, n):
    # Matrix of predictions, one row per distinct comparison, one column per world.
    if not plan.probes:
        return np.empty((0, n))
    size = (n+7)//8
    raw = b"".join(q.yes.to_bytes(size, "little") for q in plan.probes)
    bits = np.frombuffer(raw, dtype=np.uint8).reshape(len(plan.probes), size)
    return np.unpackbits(bits, axis=1, count=n, bitorder="little").astype(np.float64)


def _entropy(p):
    p = np.clip(p, 1e-15, 1-1e-15)
    return -p*np.log2(p) - (1-p)*np.log2(1-p)


def _estimate(state):
    """Integrate each source's Bernoulli accuracy under a Beta prior per world."""
    size = len(state.space.pool)
    likelihood, reliability = [], []
    for source in state.sources:
        checks = state.checks.get(source, ())
        a = 1 + sum(checks)
        b = 2 + len(checks) - a
        correct = np.zeros(size, dtype=np.int32)
        n = 0
        for item in state.history:
            q, same = item["question"], item["same"]
            if q["source"] == source and q["action"] != "control" and same is not None:
                correct += state.outcomes[q["index"]] == same
                n += 1
        # Factors independent of the world cancel during normalization.
        values = np.array([math.lgamma(a+k) + math.lgamma(b+n-k) for k in range(n+1)])
        likelihood.append(values[correct])
        reliability.append((a+correct)/(a+b+n))
    log_full = np.sum(likelihood, axis=0)
    # Row zero uses everyone. Each subsequent row removes one source entirely.
    scores = np.vstack([log_full, *(log_full-x for x in likelihood)])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    winner = int(weights[0].argmax())
    confidence = weights[:, winner]
    second = np.partition(weights, -2, axis=1)[:, -2]
    stable = bool(np.all(confidence > second+1e-12))
    accepted = bool(confidence[0] >= CONFIDENCE and stable)
    stats = dict(winner=winner, probability=round(float(confidence[0]), 10),
                 without=[round(float(p), 10) for p in confidence[1:]], stable=stable,
                 reliability={s: round(float(weights[0] @ p), 10)
                              for s, p in zip(state.sources, reliability, strict=True)})
    return weights, reliability, stats, accepted


def _select(state, weights, reliability):
    """Plan a grounded check, a new observation, or a cross-source verification."""
    turns = {s: [] for s in state.sources}
    asked = set()
    for item in state.history:
        q = item["question"]
        turns[q["source"]].append(item)
        if q["action"] != "control":
            asked.add(q["index"])
    best = None
    for j, source in enumerate(state.sources):
        items = turns[source]
        if sum(t["same"] is None for t in items) >= 2:
            continue
        used = {t["question"]["index"] for t in items if t["question"]["action"] != "control"}
        count = len(items)-len(used)
        # Revisit calibration after each six substantive questions. A refusal
        # consumes a turn and provides no evidence about accuracy.
        warm = any(row[0] == source for row in (state.previous or {}).get("rows", []))
        need = (1 if warm else 2) + len(used)//6
        evidence = state.checks.get(source, ())
        if evidence and 2*sum(evidence) == len(evidence):
            need = max(need, 4)
        if count < len(state.controls) and count < need:
            left, right, _ = state.controls[count]
            return dict(source=source, action="control", index=count, left=left, right=right,
                        gain=None, priority=None)
        if not evidence or len(state.sources) == 1:
            continue
        # A query cannot affect the posterior from which its respondent was
        # excluded. Optimize mean information gain on all the other rows.
        w = np.delete(weights, j+1, axis=0)
        p = reliability[j]
        yes = (w * (2*p-1)) @ state.outcomes.T + (w @ (1-p))[:, None]
        gain = (_entropy(yes) - (w @ _entropy(p))[:, None]).mean(axis=0)
        for i, probe in enumerate(state.plan.probes):
            if i in used:
                continue
            value = round(float(gain[i]), 10)
            # Discount repeated use of the same informant. Otherwise the most
            # confident source can monopolize the remaining questions.
            priority = round(float(gain[i]) / (3+len(used)), 10)
            if priority <= 0 or (best and priority <= best["priority"]):
                continue
            best = dict(source=source, action="cross_check" if i in asked else "ask",
                        index=i, left=probe.left, right=probe.right, gain=value, priority=priority)
    return best


def _advance(core, state):
    size = len(state.space.pool)
    stats = None
    pool = state.space.pool
    if size <= 1:
        reason = "observations" if size else state.space.report["status"]
    else:
        weights, reliability, stats, accepted = _estimate(state)
        reason = "budget"
        if accepted:
            pool = [pool[stats["winner"]]]
            reason = "confirmed"
        elif len(state.history) < state.budget:
            q = _select(state, weights, reliability)
            if q:
                q["turn"] = len(state.history)+1
                q["text"] = (f'Do “{state.texts[q["left"]]}” and '
                             f'“{state.texts[q["right"]]}” describe the same outcome?')
                core.external_operator_stream = replace(state, pending=q)
                return dict(question=q.copy(), batches=[])
            reason = "one_source" if len(state.sources) == 1 else "no_informative_question"

    # On deferral only signs already forced by the transcript can be written.
    memory, report = consolidate(state.space, pool, state.memory)
    report = dict(report, initial=size, policy="trust", budget=state.budget,
                  sources=list(state.sources), stop=reason, history=list(state.history),
                  posterior=stats, deferred=size > 1 and len(pool) > 1)
    if state.checks:
        rows = list(state.checks.items())[-MAX_PROFILES:]
        core.source_trust = dict(version=1, rows=[[s, list(values)] for s, values in rows])
    if memory is not state.memory:
        core.operator_memory = memory
    vars(core).pop("external_operator_stream", None)
    return dict(question=None, batches=[report])


@torch.no_grad()
def observe_trust_stream(core, chunk, *, final=False, sources=(), budget=42):
    """On the final chunk provide the available source IDs, never their labels."""
    require_operator_learning(core)
    if not isinstance(chunk, str) or type(final) is not bool:
        raise TypeError("Expected text and a boolean final flag")
    if type(budget) is not int or not 0 <= budget <= MAX_TURNS:
        raise ValueError("Invalid question budget")
    if final and (type(sources) not in (tuple, list) or not 1 <= len(sources) <= MAX_SOURCES
                  or not all(map(_identifier, sources)) or len(set(sources)) != len(sources)):
        raise ValueError("Expected distinct source identifiers")
    old = getattr(core, "external_operator_stream", None)
    if old is not None and type(old) is not TrustTranscript:
        raise ValueError("Finish the current stream or pending question first")
    session = (replace(old, visits=old.visits.copy(), texts=old.texts.copy())
               if old else TrustTranscript(revise=False))
    memory = getattr(core, "operator_memory", None)
    _, events = feed_text(session, core, chunk, final, memory)
    receipt = dict(clock=session.clock, final=final, events=events)
    if not final:
        core.external_operator_stream = session
        return dict(receipt, question=None, batches=[])
    space = prepare(session.visits)
    plan = build_plan(space)
    previous = getattr(core, "source_trust", None)
    state = Session(space, plan, session.texts, tuple(sources), budget, _controls(space),
                    _outcomes(plan, len(space.pool)), profiles(previous), previous, memory)
    return dict(receipt, **_advance(core, state))


@torch.no_grad()
def answer_trust(core, question, source, same):
    """Consume only the selected source's reply. None means unavailable."""
    require_operator_learning(core)
    state = getattr(core, "external_operator_stream", None)
    if not isinstance(state, Session) or not state.pending:
        raise ValueError("No outstanding trust question")
    q = state.pending
    if not isinstance(question, dict) or question != q or source != q["source"]:
        raise ValueError("Changed question or wrong source")
    if same is not None and type(same) is not bool:
        raise TypeError("Reply must be True, False or None")
    if (getattr(core, "operator_memory", None) is not state.memory or
            getattr(core, "source_trust", None) is not state.previous):
        raise RuntimeError("Learning state changed during clarification")
    checks = state.checks.copy()
    verified = None
    if q["action"] == "control" and same is not None:
        verified = same == state.controls[q["index"]][2]
        checks[source] = (checks.pop(source, ()) + (verified,))[-WINDOW:]
    item = dict(question=q, same=same, verified=verified)
    return _advance(core, replace(state, checks=checks, pending=None, history=state.history+(item,)))
