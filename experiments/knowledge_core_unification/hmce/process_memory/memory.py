"""A sparse hierarchy of local phases and conditional transitions."""

from dataclasses import dataclass

import numpy as np

from ..active_causality.model import TOLERANCE
from ..discovery import frozen
from .laws import Gate, Law, Process, candidates
from .separation import Journal, Mixture, Unresolved, validate


def unique(options):
    choices = set(options)
    return choices.pop() if len(choices) == 1 else None


def infer(log, *, library=None, align=True, independent=False, fallback=False):
    """Infer local dynamics before admitting observable or hidden parents.

    A visible dependency uses the state before the command, so reciprocal
    influences do not require solving simultaneous equations. A phase-specific
    gate must have a parent whose history has already been resolved.
    """
    size = len(log.chart.groups)
    nodes = {}
    trajectories = {}
    options = {"library": library, "align": align, "fallback": fallback}

    def retain(i, process):
        if process is None:
            return
        phase = 0
        path = []
        buttons = log.chart.groups[i]
        gate = process.gate
        for t, button in enumerate(log.actions):
            path.append(phase)
            if button not in buttons:
                continue
            enabled = False
            if gate is not None:
                enabled = (
                    bool(log.bits[t, gate.parent])
                    if gate.phase is None
                    else trajectories[gate.parent][t] == gate.phase
                )
            phase = process.move(phase, buttons.index(button), enabled)
        if phase != process.end:
            raise AssertionError("inconsistent local replay")
        nodes[i] = process
        trajectories[i] = path

    for i in range(size):
        retain(i, unique(candidates(log, i, **options)))
    if independent and len(nodes) != size:
        raise Unresolved("dependent")

    for i in range(size):
        if i not in nodes:
            available = []
            for j in range(size):
                if i != j:
                    available.extend(
                        candidates(log, i, Gate(j, None), log.bits[:, j], **options)
                    )
            retain(i, unique(available))

    while len(nodes) < size:
        found = {}
        for i in range(size):
            if i in nodes:
                continue
            available = []
            for j, parent in nodes.items():
                outputs = parent.law.outputs
                for state, visible in enumerate(outputs):
                    # A unique emission is already handled by a visible gate.
                    if outputs.count(visible) == 1:
                        continue
                    mask = [s == state for s in trajectories[j]]
                    available.extend(
                        candidates(log, i, Gate(j, state), mask, **options)
                    )
            found[i] = unique(available)
        if not any(found.values()):
            raise Unresolved("unidentified")
        for i, process in found.items():
            retain(i, process)
    return tuple(nodes[i] for i in range(size))


@dataclass(frozen=True, eq=False)
class Network:
    chart: Mixture
    processes: tuple[Process, ...]
    address: tuple[tuple[int, int], ...]

    @classmethod
    def build(cls, log, **options):
        nodes = infer(log, **options)
        ports = {
            a: (i, k) for i, g in enumerate(log.chart.groups) for k, a in enumerate(g)
        }
        return cls(log.chart, nodes, tuple(ports[j] for j in range(len(ports))))

    @property
    def links(self):
        return tuple(
            (node.gate.parent, i)
            for i, node in enumerate(self.processes)
            if node.gate is not None
        )

    @property
    def cells(self):
        return sum(len(p.law.edges) * len(p.law.edges[0]) for p in self.processes)

    def _validate_state(self,state):
        if type(state) is not tuple or len(state)!=len(self.processes) or any(type(s) is not int or not 0<=s<len(p.law.outputs) for s,p in zip(state,self.processes,strict=True)):
            raise ValueError("invalid explicit phase state")

    def bits(self, state):
        self._validate_state(state)
        return tuple(
            p.law.outputs[s] for p, s in zip(self.processes, state, strict=True)
        )

    def signal(self, state):
        return self.chart.decode(self.bits(state))

    def step(self, state, button, *, coupled=True):
        self._validate_state(state)
        if type(coupled) is not bool:raise ValueError("explicit coupling mode required")
        if type(button) is not int or not 0 <= button < len(self.address):
            raise ValueError("unavailable command")
        index, slot = self.address[button]
        process = self.processes[index]
        gate = process.gate
        enabled = False
        if gate is not None and coupled:
            parent = state[gate.parent]
            output = self.processes[gate.parent].law.outputs[parent]
            enabled = gate.enabled(parent, output)
        nxt = process.move(state[index], slot, enabled)
        return state[:index] + (nxt,) + state[index + 1 :]

    def advance(self, state, commands):
        self._validate_state(state)
        for command in commands:
            state = self.step(state, command)
        return state


@dataclass(frozen=True, eq=False)
class Memory:
    network: Network
    state: tuple[int, ...]
    groups: frozenset[str]

    @property
    def execution_permitted(self):
        return False

    def export(self) -> tuple[Law, ...]:
        # Only local graphs cross the boundary. Drop all positions, links and vectors.
        return tuple(dict.fromkeys(p.law for p in self.network.processes))

    def project(self, commands):
        return frozen(self.network.signal(self.network.advance(self.state, commands)))

    def advance(self, commands):
        state = self.network.advance(self.state, commands)
        return Memory(self.network, state, self.groups)

    def challenge(self, events):
        """Check an uninterrupted continuation. Never refit on review signals."""
        checked = Proposal(self.network, self.state, self.groups).review([events])
        return checked.advance(tuple(e.command for e in events))


@dataclass(frozen=True, eq=False)
class Proposal:
    network: Network
    state: tuple[int, ...]
    groups: frozenset[str]

    def review(self, branches):
        """Check independent continuations of a single anchor, returning that anchor."""
        groups = self.groups
        confirmed = [0] * len(self.network.processes)
        for events in branches:
            groups = validate(events, len(self.network.address), groups)
            state = self.state
            for e in events:
                if np.linalg.norm(self.network.signal(state) - e.before) > TOLERANCE:
                    raise Unresolved("wrong_context")
                state = self.network.step(state, e.command)
                prediction = self.network.signal(state)
                if e.after is None:
                    continue
                if np.linalg.norm(prediction - e.after) > TOLERANCE:
                    raise Unresolved("wrong_prediction")
                confirmed[self.network.address[e.command][0]] += 1
        if min(confirmed) < 3:
            raise Unresolved("short_review")
        return Memory(self.network, self.state, groups)


def propose(log, *, source=None, align=True, independent=False, fallback=False):
    if source is not None and not isinstance(source, Memory):
        raise ValueError("verified source memory required")
    net = Network.build(
        log,
        library=source.export() if source is not None else None,
        align=align,
        independent=independent,
        fallback=fallback,
    )
    state = tuple(p.end for p in net.processes)
    return Proposal(net, state, log.groups)


def qualify(log, review, **options):
    anchor = propose(log, **options).review([review])
    return anchor.advance(tuple(e.command for e in review))


def learn(
    history,
    review,
    *,
    controls,
    source=None,
    align=True,
    independent=False,
    fallback=False,
):
    log = Journal.learn(history, controls)
    return qualify(
        log,
        review,
        source=source,
        align=align,
        independent=independent,
        fallback=fallback,
    )
