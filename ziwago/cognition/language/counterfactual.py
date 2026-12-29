"""Identify binary operators by resettable, compositional experiments.

The host binds token sequences to a separate environment. It sets one bit,
executes the requested operators in order and returns only the terminal bit.
Testimony sets a reference prediction but cannot eliminate any hypothesis.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import combinations
import random

import torch

from .clarification import Probe, Transcript, build_plan, narrow
from .operator_memory import require_operator_learning
from .operator_stream import feed_text
from .predictive import MAX_KEYS, Hypotheses, consolidate, prepare
from .trust import MAX_SOURCES, _identifier


class ExperimentTranscript(Transcript):
    pass


@dataclass(frozen=True)
class Program:
    indices: tuple[int, ...]
    flip: int  # worlds in which the full sequence reverses the initial state


@dataclass(frozen=True)
class Lab:
    space: Hypotheses
    texts: dict
    probes: tuple[Probe, ...]
    programs: tuple[Program, ...]
    sources: tuple[str, ...]
    environment: str
    budget: int
    seed: int
    policy: str
    memory: dict | None
    live: int
    spent: int = 0  # subset of live that has used its one allowed sensor error
    reference: int | None = None
    history: tuple = ()
    pending: tuple | None = None

    @property
    def reports(self):
        return 2*len(self.probes) if self.sources else 0


def _compile(space, texts, sources, environment, budget, seed, policy, memory):
    plan = build_plan(space)
    probes = tuple(p for p in plan.probes if not p.comparison)
    programs = []
    for length in (2, 3):
        for indices in combinations(range(len(plan.columns)), length):
            flip = 0
            for i in indices:
                flip ^= plan.full ^ plan.columns[i]
            programs.append(Program(indices, flip))
    if policy == "random":
        random.Random(seed).shuffle(programs)
    return Lab(space, texts, probes, tuple(programs), tuple(sources), environment,
               budget, seed, policy, memory, plan.full)


def _reference(state):
    """Minimize disagreements with the reports. This affects only reset polarity."""
    agreements = []
    for event in state.history:
        if event["reply"] is not None:
            mask = state.probes[event["question"]["index"]].yes
            agreements.append(mask if event["reply"] else ~mask)
    return max(range(len(state.space.pool)),
               key=lambda i: sum((m >> i) & 1 for m in agreements))


def _choose(state):
    step = len(state.history) - state.reports
    if state.policy == "random":
        return state.programs[step] if step < len(state.programs) else None

    clean = state.live ^ state.spent
    remaining = state.budget - len(state.history)
    total, fresh = state.live.bit_count(), clean.bit_count()
    volume = total + remaining * fresh
    best, choice = None, None
    for program in state.programs:
        yes = state.live & program.flip
        if not yes or yes == state.live:
            continue
        n = yes.bit_count()
        # With k trials left each clean world permits k+1 future bit strings.
        # A reversal now leaves k of them if predicted, otherwise only one.
        branch = n + (remaining-2)*(yes & clean).bit_count() + fresh
        score = (abs(volume-2*branch), abs(total-2*n))
        if best is None or score < best:
            best, choice = score, program
    return choice


def _finish(core, state, reason):
    # An ambiguous or inconsistent experiment cannot add speculative credit.
    solved = state.live.bit_count() == 1
    winner = state.live.bit_length()-1 if solved else None
    pool = [state.space.pool[winner]] if solved else state.space.pool
    memory, report = consolidate(state.space, pool, state.memory)
    conflicts = {s: [] for s in state.sources}
    if solved:
        for event in state.history[:state.reports]:
            q, reply = event["question"], event["reply"]
            if reply is not None and bool(state.probes[q["index"]].yes & state.live) != reply:
                conflicts[q["source"]].append(q["index"])
    report = dict(report, initial=len(state.space.pool), policy=state.policy, seed=state.seed,
                  budget=state.budget, environment=state.environment, sources=list(state.sources),
                  reference=state.reference, winner=winner, remaining=state.live.bit_count(),
                  deferred=not solved, conflicts=conflicts, history=list(state.history), stop=reason)
    if memory is not state.memory:
        core.operator_memory = memory
    vars(core).pop("external_operator_stream", None)
    return dict(question=None, batches=[report])


def _advance(core, state):
    turn = len(state.history)
    if not state.live:
        reason = "inconsistent_environment" if turn else state.space.report["status"]
        return _finish(core, state, reason)
    if state.live.bit_count() == 1:
        return _finish(core, state, "verified" if turn else "observations")
    if turn >= state.budget:
        return _finish(core, state, "budget")

    if turn < state.reports:
        index = turn // 2
        p = state.probes[index]
        source = state.sources[turn % len(state.sources)]
        question = dict(turn=turn+1, action="report", source=source, index=index,
                        left=p.left, right=p.right,
                        text=f'Do “{state.texts[p.left]}” and “{state.texts[p.right]}” describe the same outcome?')
        mask = None
    else:
        if state.reference is None:
            state = replace(state, reference=_reference(state))
        chosen = _choose(state)
        if chosen is None:
            return _finish(core, state, "exhausted")
        # Reset so that the reported world predicts a terminal zero.
        start = bool(chosen.flip & (1 << state.reference))
        mask = ~chosen.flip if start else chosen.flip
        question = dict(turn=turn+1, action="experiment", source=state.environment,
                        start=start, operators=[list(state.space.keys[i]) for i in chosen.indices])
    core.external_operator_stream = replace(state, pending=(question, mask))
    return dict(question=deepcopy(question), batches=[])


@torch.no_grad()
def observe_counterfactual_stream(core, chunk, *, final=False, sources=(), environment="environment",
                                  budget=39, seed=0, policy="active"):
    """Request two rotating reports per test if speakers are supplied, then act."""
    require_operator_learning(core)
    if not isinstance(chunk, str) or type(final) is not bool:
        raise TypeError("Expected text and a boolean final flag")
    if (type(seed) is not int or type(budget) is not int or not 0 <= budget <= 5*MAX_KEYS
            or policy not in ("active", "random")):
        raise ValueError("Invalid budget, seed or policy")
    if final and (type(sources) not in (tuple, list) or len(sources) == 1 or len(sources) > MAX_SOURCES
                  or not all(map(_identifier, sources)) or len(set(sources)) != len(sources)
                  or not _identifier(environment) or environment in sources):
        raise ValueError("Expected distinct sources and a separate environment")
    old = getattr(core, "external_operator_stream", None)
    if old is not None and type(old) is not ExperimentTranscript:
        raise ValueError("Finish the current stream or experiment first")
    session = (replace(old, visits=old.visits.copy(), texts=old.texts.copy())
               if old else ExperimentTranscript(revise=False))
    memory = getattr(core, "operator_memory", None)
    _, events = feed_text(session, core, chunk, final, memory)
    receipt = dict(clock=session.clock, final=final, events=events)
    if not final:
        core.external_operator_stream = session
        return dict(receipt, question=None, batches=[])
    state = _compile(prepare(session.visits), session.texts, sources, environment,
                     budget, seed, policy, memory)
    return dict(receipt, **_advance(core, state))


@torch.no_grad()
def answer_counterfactual(core, question, source, reply):
    """Consume the requested report or terminal bit. None is a charged erasure."""
    require_operator_learning(core)
    state = getattr(core, "external_operator_stream", None)
    if not isinstance(state, Lab) or not state.pending:
        raise ValueError("No outstanding experiment")
    expected, mask = state.pending
    if not isinstance(question, dict) or question != expected or source != expected["source"]:
        raise ValueError("Changed question or wrong source")
    if reply is not None and type(reply) is not bool:
        raise TypeError("Reply must be True, False or None")
    if getattr(core, "operator_memory", None) is not state.memory:
        raise RuntimeError("Learning state changed during experiment")
    live, spent = state.live, state.spent
    if mask is not None and reply is not None:
        live, spent = narrow(live, spent, mask, reply, True)
    event = dict(question=expected, reply=reply, remaining=live.bit_count(),
                 one_conflict=spent.bit_count())
    return _advance(core, replace(state, live=live, spent=spent, pending=None,
                                  history=state.history+(event,)))
