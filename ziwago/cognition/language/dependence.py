"""Audit shared reporting errors against a separate observation channel.

Speakers answer a common panel. A witness checks a small adaptive subset.
Agreement without a confirmed error is never evidence of copying.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from math import comb, lcm
import random

import torch

from .clarification import Probe, Transcript, build_plan
from .operator_memory import require_operator_learning
from .operator_stream import feed_text
from .predictive import MAX_KEYS, Hypotheses, consolidate, prepare
from .trust import MAX_SOURCES, _identifier

MAX_TURNS = (MAX_SOURCES+1)*MAX_KEYS
CHECKS = 3
MIN_ODDS = 4


class PanelTranscript(Transcript):
    pass


@dataclass(frozen=True)
class Panel:
    space: Hypotheses
    probes: tuple[Probe, ...]
    texts: dict
    sources: tuple[str, ...]
    witness: str | None
    budget: int
    seed: int
    grouped: bool
    memory: dict | None
    history: tuple = ()
    pending: dict | None = None


def _evidence(state):
    votes = {s: {} for s in state.sources}
    checked, attempted = {}, set()
    live = (1 << len(state.space.pool))-1
    for item in state.history:
        q, reply = item["question"], item["same"]
        i = q["index"]
        if q["action"] == "observe":
            attempted.add(i)
            if reply is not None:
                checked[i] = reply
                mask = state.probes[i].yes
                live &= mask if reply else ~mask
        elif reply is not None:
            votes[q["source"]][i] = reply
    return votes, checked, attempted, live


def _challenge(state, votes, checked, attempted, live):
    """Prioritize two disputes then a possible common blind spot."""
    options = []
    for i, probe in enumerate(state.probes):
        if i in attempted:
            continue
        yes = (probe.yes & live).bit_count()
        balance = min(yes, live.bit_count()-yes)
        if not balance:
            continue
        replies = [v[i] for v in votes.values() if i in v]
        minority = min(sum(replies), len(replies)-sum(replies))
        priority = minority if len(checked) < 2 else -minority
        options.append(((priority, len(replies), balance), i))
    if not options:
        return None
    rank = max(k for k, _ in options)
    tied = [i for k, i in options if k == rank]
    return random.Random(state.seed+len(attempted)).choice(tied)


def _groups(votes, checked):
    """Conservative risk domains, not statements about intent or provenance."""
    groups = [{s} for s in votes]
    pairs = []
    for a, b in combinations(votes, 2):
        common = votes[a].keys() & votes[b].keys()
        same = sum(votes[a][i] == votes[b][i] for i in common)
        shared = sorted(i for i in common & checked.keys()
                        if votes[a][i] == votes[b][i] != checked[i])
        linked = len(shared) >= 2 and 4*same >= 3*len(common)
        pairs.append(dict(left=a, right=b, common=len(common), agree=same,
                          shared_errors=shared, linked=linked))
        if linked:
            first = next(g for g in groups if a in g)
            second = next(g for g in groups if b in g)
            if first is not second:
                first.update(second)
                groups.remove(second)
    return pairs, [[s for s in votes if s in group] for group in groups]


def _rank(probes, votes, groups, live):
    """Exact likelihood ratios under unknown, possibly inverted polarity.

    Beta(1,1) integrates n reports with d mismatches to
    1 / ((n+1) * binom(n,d)). Average log likelihood within a risk
    group. Raising to the common denominator avoids floating-point ties.
    """
    scale = lcm(*(len(g) for g in groups))
    exponents = {s: scale//len(g) for g in groups for s in g}
    masks = {s: [(probes[i].yes if y else ~probes[i].yes) for i, y in v.items()]
             for s, v in votes.items()}
    ranked = []
    while live:
        bit = live & -live
        live ^= bit
        cost, support = 1, []
        for s, answers in masks.items():
            n = len(answers)
            d = sum(not (bit & mask) for mask in answers)
            cost *= comb(n, d)**exponents[s]
            if n == len(probes) and d in (0, n):
                support.append([s, -1 if d else 1])
        ranked.append((cost, bit.bit_length()-1, support))
    ranked.sort()
    best, winner, support = ranked[0]
    runner = ranked[1][0] if len(ranked) > 1 else None
    sufficient = runner is None or (bool(support) and runner >= best * MIN_ODDS**scale)
    return dict(winner=winner, cost=best, runner=runner, scale=scale,
                supporting_views=support, sufficient=sufficient)


def _finish(core, state, reason, votes, checked, live):
    size = len(state.space.pool)
    pool = state.space.pool
    pairs, groups = _groups(votes, checked)
    independent = [[s] for s in state.sources]
    ranking = None
    if live and size > 1 and checked and (len(checked) >= CHECKS or live.bit_count() == 1):
        ranking = _rank(state.probes, votes, groups if state.grouped else independent, live)
        if ranking["sufficient"]:
            pool = [pool[ranking["winner"]]]
            reason = "witness_only" if live.bit_count() == 1 else "confirmed"
        else:
            reason = "weak_evidence"
    # Deferral publishes only the original transcript's unanimous signs.
    memory, report = consolidate(state.space, pool, state.memory)
    report = dict(report, initial=size, policy="grouped" if state.grouped else "independent",
                  budget=state.budget, seed=state.seed, sources=list(state.sources),
                  witness=state.witness, history=list(state.history), checks=len(checked),
                  remaining_after_checks=live.bit_count(), pairs=pairs, groups=groups,
                  ranking=ranking, deferred=len(pool) > 1, stop=reason)
    if memory is not state.memory:
        core.operator_memory = memory
    vars(core).pop("external_operator_stream", None)
    return dict(question=None, batches=[report])


def _advance(core, state):
    votes, checked, attempted, live = _evidence(state)
    turn = len(state.history)
    panel_size = len(state.probes)*len(state.sources)
    if len(state.space.pool) <= 1:
        reason = "observations" if live else state.space.report["status"]
    elif not live:
        reason = "inconsistent_witness"
    elif live.bit_count() == 1 or len(checked) >= CHECKS:
        reason = "checked"
    elif turn >= state.budget:
        reason = "budget"
    elif turn < panel_size:
        index, slot = divmod(turn, len(state.sources))
        return _ask(core, state, index, state.sources[slot], "report")
    elif state.witness is None:
        reason = "unverified"
    else:
        index = _challenge(state, votes, checked, attempted, live)
        if index is not None:
            return _ask(core, state, index, state.witness, "observe")
        reason = "insufficient_checks"
    return _finish(core, state, reason, votes, checked, live)


def _ask(core, state, index, source, action):
    p = state.probes[index]
    question = dict(turn=len(state.history)+1, action=action, source=source,
                    index=index, left=p.left, right=p.right,
                    text=f'Do “{state.texts[p.left]}” and “{state.texts[p.right]}” describe the same outcome?')
    core.external_operator_stream = replace(state, pending=question)
    return dict(question=question.copy(), batches=[])


@torch.no_grad()
def observe_dependence_stream(core, chunk, *, final=False, sources=(), witness=None,
                              budget=42, seed=0, grouped=True):
    """Use only the closing call's roster. A witness must be independent of that roster."""
    require_operator_learning(core)
    if not isinstance(chunk, str) or type(final) is not bool or type(grouped) is not bool:
        raise TypeError("Expected text and boolean flags")
    if type(seed) is not int or type(budget) is not int or not 0 <= budget <= MAX_TURNS:
        raise ValueError("Invalid budget or seed")
    if final and (type(sources) not in (tuple, list) or not 2 <= len(sources) <= MAX_SOURCES
                  or not all(map(_identifier, sources)) or len(set(sources)) != len(sources)
                  or (witness is not None and (not _identifier(witness) or witness in sources))):
        raise ValueError("Expected distinct sources and a separate witness")
    old = getattr(core, "external_operator_stream", None)
    if old is not None and type(old) is not PanelTranscript:
        raise ValueError("Finish the current stream or question first")
    session = (replace(old, visits=old.visits.copy(), texts=old.texts.copy())
               if old else PanelTranscript(revise=False))
    memory = getattr(core, "operator_memory", None)
    _, events = feed_text(session, core, chunk, final, memory)
    receipt = dict(clock=session.clock, final=final, events=events)
    if not final:
        core.external_operator_stream = session
        return dict(receipt, question=None, batches=[])
    space = prepare(session.visits)
    probes = tuple(p for p in build_plan(space).probes if not p.comparison)
    state = Panel(space, probes, session.texts, tuple(sources), witness, budget, seed, grouped, memory)
    return dict(receipt, **_advance(core, state))


@torch.no_grad()
def answer_dependence(core, question, source, same):
    """The host routes observe requests to a separately verified channel."""
    require_operator_learning(core)
    state = getattr(core, "external_operator_stream", None)
    if not isinstance(state, Panel) or not state.pending:
        raise ValueError("No outstanding panel question")
    if not isinstance(question, dict) or question != state.pending or source != state.pending["source"]:
        raise ValueError("Changed question or wrong source")
    if same is not None and type(same) is not bool:
        raise TypeError("Reply must be True, False or None")
    if getattr(core, "operator_memory", None) is not state.memory:
        raise RuntimeError("Learning state changed during clarification")
    item = dict(question=state.pending, same=same)
    return _advance(core, replace(state, pending=None, history=state.history+(item,)))
