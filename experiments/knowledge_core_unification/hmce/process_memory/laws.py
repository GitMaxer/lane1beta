"""Induce local machines and move their transition laws across sensor charts."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

from ..state_discovery.automaton import induce


@dataclass(frozen=True)
class Law:
    """No phase, environment, parent, command ID or sensor coordinates."""

    edges: tuple[tuple[int, ...], ...]
    outputs: tuple[int, ...]
    switched: int | None

    @property
    def arity(self):
        return len(self.edges[0]) - int(self.switched is not None)


@dataclass(frozen=True)
class Gate:
    parent: int
    # None means the parent's visible bit. An integer selects a hidden phase.
    phase: int | None

    def enabled(self, node, output):
        return bool(output) if self.phase is None else node == self.phase


@dataclass(frozen=True)
class Process:
    law: Law
    gate: Gate | None
    end: int
    imported: bool = False

    def move(self, state, button, enabled):
        extra = enabled and button == self.law.switched
        return self.law.edges[state][-1 if extra else button]


def normalize(edges, outputs, order, switched):
    """Renumber states by their first visit in the destination trace."""
    ids = {node: i for i, node in enumerate(order)}
    return Law(
        tuple(tuple(ids[target] for target in edges[node]) for node in order),
        tuple(outputs[node] for node in order),
        switched,
    )


@lru_cache(maxsize=256)
def variants(law, switched, align):
    if (switched is None) != (law.switched is None):
        return ()
    result = set()
    original = tuple(range(law.arity))
    for perm in permutations(original) if align else (original,):
        if switched is not None and perm[switched] != law.switched:
            continue
        columns = list(perm)
        if switched is not None:
            columns.append(law.arity)
        for reverse in range(2 if align and switched is not None else 1):
            if reverse:
                columns[switched], columns[-1] = columns[-1], columns[switched]
            edges = tuple(tuple(row[j] for j in columns) for row in law.edges)
            for flip in range(2 if align else 1):
                outputs = tuple(x ^ flip for x in law.outputs)
                for start in range(len(outputs)):
                    result.add((edges, outputs, start))
    return tuple(sorted(result))


def from_library(library, arity, switched, align, start, trace):
    """Match all consistent orientations. No graph from the target is supplied."""
    for law in library:
        if law.arity != arity:
            continue
        for edges, outputs, state in variants(law, switched, align):
            if outputs[state] != start:
                continue
            order = {state: 0}
            for button, mask in trace:
                state = edges[state][button]
                if not mask & (1 << outputs[state]):
                    break
                if state not in order:
                    order[state] = len(order)
            else:
                if len(order) == len(outputs):
                    yield normalize(edges, outputs, order, switched), order[state]


def local_models(arity, switched, start, trace, library=None, align=True):
    if library is not None:
        yield from from_library(library, arity, switched, align, start, trace)
        return
    stream = [((command,), mask) for command, mask in trace]
    result = induce(stream, arity + int(switched is not None), 2, limit=3, horizon=6)
    for m in result.models:
        if m.outputs[0] == start:
            yield Law(m.edges, m.outputs, switched), m.end


def candidates(
    log, index, gate=None, slots=None, *, library=None, align=True, fallback=False
):
    group = log.chart.groups[index]
    codes = {button: j for j, button in enumerate(group)}
    times = [t for t, a in enumerate(log.actions) if a in codes]
    start = int(log.bits[0, index])
    for switch in range(len(group)) if gate else (None,):
        trace = []
        for t in times:
            command = codes[log.actions[t]]
            if command == switch and slots[t]:
                command = len(group)
            mask = 1 << int(log.bits[t + 1, index]) if t + 1 < len(log.bits) else 3
            trace.append((command, mask))
        if switch is not None:
            observed = {a for a, _ in trace}
            if switch not in observed or len(group) not in observed:
                continue
        sources = (library, None) if fallback and library is not None else (library,)
        for bank in sources:
            matched = False
            for law, end in local_models(len(group), switch, start, trace, bank, align):
                if switch is not None and all(
                    row[switch] == row[-1] for row in law.edges
                ):
                    continue
                matched = True
                yield Process(law, gate, end, bank is not None)
            if matched:
                break
