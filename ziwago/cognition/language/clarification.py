"""Bounded yes/no clarification of unordered, binary-attribute episodes.

Only observed utterances are eligible. Asking never changes long-term
memory. A response describes equal outcomes, not equal episode identities.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
import math
import random

import torch

from .operator_memory import require_operator_learning
from .operator_stream import feed_text
from .predictive import MAX_KEYS, Hypotheses, PredictiveSession, consolidate, prepare

POLICIES = ("gain", "direct", "random", "robust")


@dataclass
class Transcript(PredictiveSession):
    texts: dict = field(default_factory=dict)

    def close_unit(self, core, delimiter, memory):
        text = self.partial.strip()
        memory, event = super().close_unit(core, delimiter, memory)
        if event and event["status"] == "stored":
            self.texts[event["at"]] = text
        return memory, event


@dataclass(frozen=True)
class Probe:
    left: int
    right: int
    comparison: bool
    yes: int  # One bit per hypothesis in the original pool.


@dataclass(frozen=True)
class Plan:
    full: int
    columns: tuple[int, ...]
    probes: tuple[Probe, ...]

    def settled(self, live):
        return sum((col & live) in (0, live) for col in self.columns) if live else 0


def build_plan(space):
    """Compile same-subject tests from the sensory signs and the surviving pool."""
    full = (1 << len(space.pool)) - 1
    if not full:
        return Plan(0, (), ())
    columns = tuple(sum(1 << i for i, value in enumerate(col) if value > 0)
                    for col in zip(*space.pool))
    index = {k: i for i, k in enumerate(space.keys)}
    options = []
    for track in space.tracks.values():
        # A binary axis only needs one plain reference. Every other plain
        # fact partitions the hypotheses identically, up to complementation.
        ref, direction = next((v, side) for v, side in track if not v.span)
        claims = []
        for v, side in track:
            if v.span:
                col = columns[index[space.key_at[v.at]]]
                same = col if direction == side else full ^ col
                claims.append((v.at, same))
                options.append(Probe(v.at, ref.at, False, same))
        for (i, a), (j, b) in combinations(claims, 2):
            options.append(Probe(i, j, True, full ^ a ^ b))
    options.sort(key=lambda q: (q.comparison, q.left, q.right))
    # Prefer the simplest wording for every equivalent binary partition.
    distinct = {}
    for q in options:
        split = min(q.yes, full ^ q.yes)
        if split:
            distinct.setdefault(split, q)
    return Plan(full, columns, tuple(distinct.values()))


def choose(plan, live, policy, seed, turn, declined=(), *, spent=0, remaining=1):
    """Maximize binary entropy with uniform prior. No test prompts or labels."""
    if policy not in POLICIES:
        raise ValueError("Invalid clarification policy")
    total = live.bit_count()
    # With k turns left, each clean hypothesis allows k+1 future reply
    # strings (truth or one error). A previously contradicted one allows
    # just one. Balance those volumes, counting an error now on the other
    # side. Break a last-turn tie by the ordinary information gain.
    clean = live ^ spent
    k = remaining if policy == "robust" else 0
    volume = total + k * clean.bit_count()
    blocked = {min(m & live, live & ~m) for m in declined}
    options = []
    for q in plan.probes:
        if policy == "direct" and q.comparison:
            continue
        yes = q.yes & live
        split = min(yes, live ^ yes)
        if split and split not in blocked:
            blocked.add(split)
            n = yes.bit_count()
            weight = n
            if k:
                matching = (yes & clean).bit_count()
                weight = k * matching + (yes & spent).bit_count() + clean.bit_count() - matching
            options.append((q, n, weight))
    if not options:
        return None
    # For equiprobable hypotheses the entropy is strictly increasing in
    # min(yes, no). Use integer ordering and deterministic tie-breaking.
    best = min(options, key=lambda x: (abs(volume - 2*x[2]), abs(total - 2*x[1])))
    q, n, weight = random.Random(seed+turn).choice(options) if policy == "random" else best
    p = n/total
    receipt = dict(turn=turn+1, left=q.left, right=q.right,
                   kind="compare" if q.comparison else "verify",
                   yes=n, no=total-n, choices=len(options),
                   best_minority=min(best[1], total-best[1]),
                   bits=-p*math.log2(p)-(1-p)*math.log2(1-p))
    if k:
        receipt.update(volume_yes=weight, volume_no=volume-weight,
                       best_volume_minority=min(best[2], volume-best[2]))
    return q, receipt


def narrow(live, spent, yes, same, robust):
    """Keep disjoint masks for zero and exactly one disagreement."""
    match = yes if same else ~yes
    if not robust:
        return live & match, 0
    clean = live ^ spent
    spent = (spent & match) | (clean & ~match)
    return (clean & match) | spent, spent


@dataclass(frozen=True)
class Dialogue:
    space: Hypotheses
    plan: Plan
    texts: dict
    live: int
    memory: dict | None
    budget: int
    policy: str
    seed: int
    spent: int = 0
    history: tuple = ()
    declined: tuple = ()
    pending: tuple | None = None


def _advance(core, state):
    if state.live.bit_count() <= 1:
        reason = "resolved" if state.live else state.space.report["status"]
    elif len(state.history) >= state.budget:
        reason = "budget"
    else:
        selected = choose(state.plan, state.live, state.policy, state.seed,
                          len(state.history), state.declined, spent=state.spent,
                          remaining=state.budget-len(state.history))
        if selected:
            probe, question = selected
            question["text"] = (f'Do “{state.texts[probe.left]}” and '
                                f'“{state.texts[probe.right]}” describe the same outcome?')
            core.external_operator_stream = replace(state, pending=(probe, question))
            return dict(question=question.copy(), batches=[])
        reason = "no_informative_question"

    survivors = [p for i, p in enumerate(state.space.pool) if state.live & (1 << i)]
    memory, report = consolidate(state.space, survivors, state.memory)
    report = dict(report, initial=len(state.space.pool), policy=state.policy, seed=state.seed,
                  budget=state.budget, stop=reason, history=list(state.history))
    if memory is not state.memory:
        core.operator_memory = memory
    vars(core).pop("external_operator_stream", None)
    return dict(question=None, batches=[report])


@torch.no_grad()
def observe_active_stream(core, chunk, *, final=False, budget=11, policy="gain", seed=0):
    """Close the input once. Only the closing call sets the selection policy."""
    require_operator_learning(core)
    if not isinstance(chunk, str) or type(final) is not bool:
        raise TypeError("Expected text and a boolean final flag")
    limit = 3*MAX_KEYS if policy == "robust" else MAX_KEYS
    if type(budget) is not int or not 0 <= budget <= limit or type(seed) is not int:
        raise ValueError("Invalid clarification budget or seed")
    if policy not in POLICIES:
        raise ValueError("Invalid clarification policy")
    old = getattr(core, "external_operator_stream", None)
    if old is not None and not isinstance(old, Transcript):
        raise ValueError("Finish the current stream or answer its question first")
    session = (replace(old, visits=old.visits.copy(), texts=old.texts.copy())
               if old else Transcript(revise=False))
    memory = getattr(core, "operator_memory", None)
    _, events = feed_text(session, core, chunk, final, memory)
    receipt = dict(clock=session.clock, final=final, events=events)
    if not final:
        core.external_operator_stream = session
        return dict(receipt, question=None, batches=[])
    space = prepare(session.visits)
    plan = build_plan(space)
    state = Dialogue(space, plan, session.texts, plan.full, memory, budget, policy, seed)
    return dict(receipt, **_advance(core, state))


@torch.no_grad()
def answer_clarification(core, question, same):
    """Consume only a reply to the pending question. A refusal costs one turn."""
    require_operator_learning(core)
    state = getattr(core, "external_operator_stream", None)
    if not isinstance(state, Dialogue) or not state.pending:
        raise ValueError("No outstanding clarification")
    probe, pending = state.pending
    if not isinstance(question, dict) or question != pending:
        raise ValueError("Stale or changed question")
    if same is not None and type(same) is not bool:
        raise TypeError("Reply must be True, False or None")
    if getattr(core, "operator_memory", None) is not state.memory:
        raise RuntimeError("Operator memory changed during clarification")
    live, spent, declined = state.live, state.spent, state.declined
    if same is None:
        declined += (probe.yes,)
    else:
        live, spent = narrow(live, spent, probe.yes, same, state.policy == "robust")
    turn = dict(question=pending, same=same, remaining=live.bit_count(),
                settled=state.plan.settled(live))
    if state.policy == "robust":
        turn["one_conflict"] = spent.bit_count()
    return _advance(core, replace(state, live=live, spent=spent, declined=declined, pending=None,
                                  history=state.history+(turn,)))
