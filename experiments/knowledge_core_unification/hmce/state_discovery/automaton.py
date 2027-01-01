"""Identify the smallest Moore machine consistent with a partially observed trace."""

from dataclasses import dataclass

MAX_STATES = 4
NODE_LIMIT = 40_000


@dataclass(frozen=True)
class Machine:
    edges: tuple[tuple[int, ...], ...]
    outputs: tuple[int, ...]
    end: int

    def advance(self, state, actions):
        for a in actions:
            state = self.edges[state][a]
        return state


@dataclass(frozen=True)
class Induction:
    models: tuple[Machine, ...]
    nodes: int
    status: str


class Windows:
    """Necessary constraints on every length-h window of completed training.

    Bit i describes a possible state *after* step i. Intersect each node's
    compatible readings with positions from which its known edges could
    reach the next window. Free edges can still reach any node. A missing
    position disproves the partial table even under that relaxation.
    """

    def __init__(self, steps, controls, effects, horizon):
        self.horizon = min(horizon, len(steps))
        self.all = (1 << len(steps)) - 1
        self.last = (self.all + 1) >> 1
        self.allowed = [
            sum(1 << i for i, (_, mask) in enumerate(steps) if mask & choice)
            for choice in range(1 << effects)
        ]
        self.next = [
            sum(
                1 << (i - 1)
                for i, (command, _) in enumerate(steps)
                if i and command == action
            )
            for action in range(controls)
        ]

    def feasible(self, edges, masks):
        reach = [self.allowed[m] for m in masks]
        for _ in range(self.horizon):
            shifted = [bits >> 1 for bits in reach] + [self.all]
            updated = []
            covered = 0
            for bits, row in zip(reach, edges, strict=True):
                possible = self.last
                for times, target in zip(self.next, row, strict=True):
                    # An unknown edge (-1) indexes the unrestricted last entry.
                    possible |= times & shifted[target]
                possible &= bits
                updated.append(possible)
                covered |= possible
            if covered != self.all:
                return False
            if reach == updated:
                break
            reach = updated
        return True


def induce(trace, controls, effects, *, limit=MAX_STATES, budget=NODE_LIMIT, horizon=0):
    """Trace entries are (commands, bit mask of possible effects). No mode IDs.

    State 0 is the unknown starting state. Name other states in order of
    first visit. Only branch on as-yet untraversed edges, never on a clock,
    specimen ID or on the order in which the evaluator names its modes.
    """
    if not (
        1 <= controls <= 4
        and 1 <= effects <= MAX_STATES
        and 1 <= limit <= MAX_STATES
        and budget > 0
        and type(horizon) is int
        and 0 <= horizon <= 6
    ):
        raise ValueError("invalid bounded search")
    any_effect = (1 << effects) - 1
    steps = []
    for actions, allowed in trace:
        if not 0 < allowed <= any_effect or not actions:
            raise ValueError("expected commands and a nonempty outcome set")
        for a in actions:
            if type(a) is not int or not 0 <= a < controls:
                raise ValueError("invalid intervention")
            steps.append((a, any_effect))
        steps[-1] = (actions[-1], allowed)
    windows = Windows(steps, controls, effects, horizon) if horizon else None
    nodes = 0
    exhausted = False

    def visit(i, state, count, masks):
        nonlocal nodes, incomplete, exhausted
        if nodes >= budget:
            exhausted = True
            return
        nodes += 1
        while i < len(steps):
            action, observed = steps[i]
            target = edges[state][action]
            if target == -1:
                if windows and count == size and not windows.feasible(edges, masks):
                    return
                for nxt in range(min(count + 1, size)):
                    edges[state][action] = nxt
                    visit(
                        i,
                        state,
                        max(nxt + 1, count),
                        masks.copy(),
                    )
                    if exhausted or incomplete:
                        break
                edges[state][action] = -1
                return
            state = target
            masks[state] &= observed
            if not masks[state]:
                return
            i += 1
        if count != size:
            return
        # A partial solution is also a competing explanation. Discarding it
        # in favor of a convenient complete one would fabricate confidence.
        if any(-1 in row for row in edges) or any(m.bit_count() != 1 for m in masks):
            incomplete = True
            return
        outputs = tuple(m.bit_length() - 1 for m in masks)
        models.append(Machine(tuple(map(tuple, edges)), outputs, state))

    for size in range(1, limit + 1):
        edges = [[-1] * controls for _ in range(size)]
        models = []
        incomplete = False
        visit(0, 0, 1, [any_effect] * size)
        if exhausted:
            return Induction((), nodes, "budget")
        if incomplete:
            return Induction((), nodes, "underidentified")
        if models:
            return Induction(tuple(models), nodes, "candidate")
    return Induction((), nodes, "inconsistent")


class Belief:
    """Track all surviving (machine, state) pairs. No state guess on ambiguity."""

    def __init__(self, models):
        if not models:
            raise ValueError("no compatible dynamics")
        self.models = models
        self.states = {(i, m.end) for i, m in enumerate(models)}
        self.resyncs = 0
        self.eligible = set(range(len(models)))

    def advance(self, actions):
        self.states = {(i, self.models[i].advance(s, actions)) for i, s in self.states}
        outputs = {self.models[i].outputs[s] for i, s in self.states}
        return next(iter(outputs)) if len(outputs) == 1 else None

    def observe(self, mask):
        retained = {
            (i, s) for i, s in self.states if mask & (1 << self.models[i].outputs[s])
        }
        if retained:
            self.states = retained
            return True
        # An unrecorded change may have invalidated the phase. Reopen every
        # compatible state, including aliases with different future behavior.
        self.states = {
            (i, s)
            for i in self.eligible
            for s, label in enumerate(self.models[i].outputs)
            if mask & (1 << label)
        }
        self.resyncs += 1
        return False
