"""Plan a matched two-branch test using only a learned hierarchy."""

from collections import deque
from dataclasses import dataclass
from itertools import product

from .separation import Unresolved


@dataclass(frozen=True)
class Contrast:
    parent: int
    child: int
    prepare: tuple[int, ...]
    change: int
    probe: tuple[int, ...]

    @property
    def words(self):
        return (self.prepare + self.probe, self.prepare + (self.change,) + self.probe)


def plan(memory, child):
    """Change one parent, then expose a discrepancy in the child's own sensor.

    For a hidden gate, require the CURRENT parent reading to be identical.
    Search only commands of the two modules, leaving every other phase fixed.
    This proposes a diagnostic in a clonable sandbox. It never issues commands.
    """
    net = memory.network
    gate = net.processes[child].gate
    if gate is None:
        return None
    parent = gate.parent
    start = memory.state
    a, b = net.chart.groups[parent], net.chart.groups[child]
    switched = b[net.processes[child].law.switched]
    queue = deque([(start, ())])
    seen = {start}
    while queue:
        state, word = queue.popleft()
        for change in a:
            other = net.step(state, change)
            if other == state:
                continue
            if gate.phase is not None and net.bits(state) != net.bits(other):
                continue
            left = net.step(state, switched)
            right = net.step(other, switched)
            if left[child] == right[child]:
                continue
            for n in range(3):
                for suffix in product(b, repeat=n):
                    u = net.advance(left, suffix)
                    v = net.advance(right, suffix)
                    if net.bits(u)[child] != net.bits(v)[child]:
                        return Contrast(
                            parent, child, word, change, (switched,) + suffix
                        )
        for command in a + b:
            nxt = net.step(state, command)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, word + (command,)))
    return None


def schedule(proposal, budget):
    """Match the two branches for every claimed link, then cover local transitions.

    Each word starts on an independent copy. One final control after each
    paired arm makes the endpoint observable even when a report is missing.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("positive review allowance required")
    net = proposal.network
    words = contrasts(proposal)
    spare = budget - sum(map(len, words))
    if spare < 0:
        raise Unresolved("probe_budget")
    contacts = [0] * len(net.processes)
    counts = {}

    def key(state, a):
        k, slot = net.address[a]
        p = net.processes[k]
        other = False
        if slot == p.law.switched:
            parent = p.gate.parent
            other = p.gate.enabled(
                state[parent], net.processes[parent].law.outputs[state[parent]]
            )
        return k, slot, state[k], other

    def apply(state, a):
        cell = key(state, a)
        contacts[cell[0]] += 1
        counts[cell] = counts.get(cell, 0) + 1
        return net.step(state, a)

    for word in words:
        state = proposal.state
        for a in word:
            state = apply(state, a)
    state = proposal.state
    tail = []
    for _ in range(spare):
        choices = []
        for a in range(len(net.address)):
            cell = key(state, a)
            k = cell[0]
            choices.append((contacts[k] < 5, -counts.get(cell, 0), -contacts[k], a))
        a = max(choices)[-1]
        state = apply(state, a)
        tail.append(a)
    if tail:
        words.append(tuple(tail))
    return tuple(words)


def contrasts(proposal):
    """Spend one guard action after each branch to observe its endpoint."""
    net = proposal.network
    words = []
    for _, child in net.links:
        probe = plan(proposal, child)
        if probe is None:
            raise Unresolved("no_contrast")
        for arm in probe.words:
            words.append(arm + (probe.probe[0],))
    return words


def invariance(proposal, child):
    """Falsify a *visible* gate by varying an aliased parent phase.

    The proposal predicts equal child responses. Select a child phase and
    an ungated suffix that would distinguish the two possible transitions
    if an unrecognized phase dependence actually existed.
    """
    net = proposal.network
    p = net.processes[child]
    gate = p.gate
    if gate is None or gate.phase is not None:
        return None
    parent = gate.parent
    inputs = net.chart.groups[child]
    causes = net.chart.groups[parent]
    trigger = inputs[p.law.switched]
    other = tuple(a for a in inputs if a != trigger)
    queue = deque([(proposal.state, ())])
    seen = {proposal.state}
    while queue:
        state, word = queue.popleft()
        for change in causes:
            alt = net.step(state, change)
            if alt == state or net.bits(state) != net.bits(alt):
                continue
            left = p.move(state[child], p.law.switched, False)
            right = p.move(state[child], p.law.switched, True)
            if left == right:
                continue
            for n in range(3):
                for suffix in product(other, repeat=n):
                    u, v = left, right
                    for a in suffix:
                        slot = net.address[a][1]
                        u, v = p.move(u, slot, False), p.move(v, slot, False)
                    if p.law.outputs[u] != p.law.outputs[v]:
                        return Contrast(
                            parent, child, word, change, (trigger,) + suffix
                        )
        for command in causes + inputs:
            nxt = net.step(state, command)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, word + (command,)))
    return None
