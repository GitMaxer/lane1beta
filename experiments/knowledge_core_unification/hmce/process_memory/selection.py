"""Choose a transferable hierarchy and its tests without peeking at review outcomes."""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from .intervention import contrasts, invariance
from .memory import Proposal, propose
from .separation import Unresolved


def distinguish(first, second, *, depth=5, budget=2048):
    """Shortest distinguishing continuation over the two local state tuples."""
    left, right = first.network, second.network
    if left.chart is not right.chart:
        raise ValueError("compare candidates of one destination only")
    start = first.state, second.state
    todo = deque([(start, ())])
    seen = {start}
    while todo:
        (x, y), word = todo.popleft()
        if len(word) >= depth:
            continue
        for a in range(len(left.address)):
            u, v = left.step(x, a), right.step(y, a)
            if left.bits(u) != right.bits(v):
                return word + (a,)
            if (u, v) not in seen and len(seen) < budget:
                todo.append(((u, v), word + (a,)))
                seen.add((u, v))
    return None


@dataclass(frozen=True)
class Review:
    candidate: Proposal
    mode: str
    words: tuple[tuple[int, ...], ...]
    distinctions: int
    invariants: int

    def verify(self, branches):
        """Return the unchanged anchor only after all fresh experiments pass."""
        branches = tuple(tuple(branch) for branch in branches)
        if tuple(tuple(e.command for e in branch) for branch in branches) != self.words:
            raise ValueError("different intervention plan")
        return self.candidate.review(branches)


def design(log, *, source=None, budget=64, test_aliases=True):
    """Commit to ONE proposal and a fixed budget before touching a copy."""
    if type(budget) is not int or budget < 1:
        raise ValueError("positive review allowance required")
    choices = {}
    for mode in ("aligned", "mixed", "cold") if source is not None else ("cold",):
        try:
            p = propose(
                log, source=source if mode != "cold" else None, fallback=mode == "mixed"
            )
        except Unresolved:
            continue
        key = tuple((node.law, node.gate, node.end) for node in p.network.processes)
        choices.setdefault(key, (mode, p))
    if not choices:
        raise Unresolved("no_fit")
    ranked = sorted(
        choices.values(),
        key=lambda entry: (
            entry[1].network.cells,
            -sum(p.imported for p in entry[1].network.processes),
        ),
    )
    mode, best = ranked[0]
    net = best.network
    words = contrasts(best)
    distinctions = 0
    for _, other in ranked[1:]:
        witness = distinguish(best, other)
        if witness:
            words.append(witness + (witness[-1],))
            distinctions += 1
    invariants = 0
    if test_aliases:
        for _, child in net.links:
            test = invariance(best, child)
            if test is not None:
                words.extend(arm + (test.probe[0],) for arm in test.words)
                invariants += 1
    spare = budget - sum(map(len, words))
    if spare < 0:
        raise Unresolved("probe_budget")
    # Keep part of the review less constrained: testing only claimed links
    # can fail to expose missing parents. Seed is independent of the world.
    rng = np.random.default_rng(515)
    counts = Counter(net.address[a][0] for word in words for a in word)
    tail = []
    for _ in range(spare):
        i = min(range(len(net.processes)), key=lambda j: counts[j])
        if counts[i] < 5:
            a = int(rng.choice(net.chart.groups[i]))
        else:
            a = int(rng.integers(len(net.address)))
        counts[net.address[a][0]] += 1
        tail.append(a)
    if tail:
        rng.shuffle(tail)
        words.append(tuple(tail))
    return Review(best, mode, tuple(words), distinctions, invariants)
