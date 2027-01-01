"""Evaluator only. Controls change a hidden mode. Only a separate probe reads it."""

from dataclasses import dataclass

import numpy as np

from ..active_causality.learner import Explorer, review
from ..active_causality.observations import CONDITIONS, Receipt, Request
from ..active_causality.world import LEVELS, World, transform
from .recovery import Interaction

TRAIN = 192
AUDIT = 72
TEST = 128
START = TRAIN + AUDIT
CONTROLS = 3

# Equal names mean indistinguishable immediate effects for *every* input.
MODES = {
    "stable": ("spin",),
    "pair": ("spin", "merge"),
    "alias": ("spin", "spin", "merge"),
    "distinct": ("spin", "merge", "fork"),
    "four": ("spin", "spin", "merge", "fork"),
    "iid": ("spin", "merge"),
    "breakdown": ("spin", "spin", "merge"),
    "shock": ("spin", "spin", "merge"),
}


class Sensor(World):
    effect = "spin"

    def step(self, port, indices, condition, hidden=None):
        if port != 0:
            raise ValueError("one anonymous probe")
        return self.outcome(indices, self.effect)

    def outcome(self, indices, effect):
        p = self.perm[0]
        changed = transform(effect, LEVELS[indices][..., p], -1)
        return changed[..., np.argsort(p)] @ np.array([64, 16, 4, 1])

    def initial(self):
        agent = Explorer(
            self.state[self.train], 1, seed=self.seed + 11, policy="hybrid"
        )
        agent.run(self.sample, 24)
        return review(
            agent,
            self.state[self.review[:24]],
            self.sample,
            reserve=24 - len(agent.log),
        )[0]

    def read(self, q, group, step):
        if step >= START:
            return self.stream(q, group)
        return self.sample(q, group, audit=step >= TRAIN)


def transitions(n, rng):
    # The cycle makes every state reachable. The other controls can undo,
    # preserve or permute a phase. No control is a visible context bit.
    cycle = np.roll(np.arange(n), -1)
    swap = np.arange(n)
    if n > 2:
        i, j = rng.choice(n, 2, replace=False)
        swap[i], swap[j] = swap[j], swap[i]
    table = np.array([cycle, swap, rng.permutation(n)])
    return table[rng.permutation(CONTROLS)]


@dataclass(frozen=True)
class Trial:
    request: Request
    actions: tuple[int, ...]
    effect: str
    shock: bool
    target: np.ndarray


class Stream:
    def __init__(self, seed, scenario, kind="synthetic", folder=None):
        self.sensor = Sensor(seed, kind, folder)
        self.prior = self.sensor.initial()
        self.previous = frozenset(self.sensor.used)
        self.rng = np.random.default_rng(seed + 500)
        self.changes = np.random.default_rng(seed + 800)
        self.scenario = scenario
        self.names = MODES[scenario]
        self.edges = transitions(len(self.names), np.random.default_rng(seed + 101))
        self.state = 0

    def next(self, i):
        w = self.sensor
        pool = w.train if i < TRAIN else w.review[24:] if i < START else w.test
        q = w.request(0, self.rng.choice(pool), CONDITIONS[self.rng.integers(8)])
        n = (
            self.rng.integers(1, 4)
            if i < START + TEST // 2
            else self.rng.integers(5, 13)
        )
        actions = tuple(map(int, self.rng.integers(CONTROLS, size=n)))
        for command in actions:
            self.state = self.edges[command, self.state]
        shock = False
        if self.scenario == "iid" or (self.scenario == "breakdown" and i >= START):
            self.state = self.changes.integers(len(self.names))
        if self.scenario == "shock" and i >= START and self.changes.random() < 0.05:
            self.state = (self.state + self.changes.integers(1, len(self.names))) % len(
                self.names
            )
            shock = True
        w.effect = self.names[self.state]
        target = w.state[w.step(0, w.ids[q.state.tobytes()], q.condition)]
        return Trial(q, actions, w.effect, shock, target)

    def receipt(self, trial, i, *, repeat=False) -> Receipt:
        # A separate specimen in the same regime. Repeats never advance time.
        group = ("repeat-" if repeat else "probe-") + str(i)
        return self.sensor.read(trial.request, group, i)

    def calibrate(self, watch=None):
        history = []
        for i in range(START):
            trial = self.next(i)
            r = self.receipt(trial, i)
            history.append(Interaction(trial.actions, r))
            if watch is not None:
                watch.observe(r)
                if watch.pending is not None:
                    watch.observe(self.receipt(trial, i, repeat=True))
        return history[:TRAIN], history[TRAIN:]

    def diagnose(self, model, q, i, plan):
        """Apply actual simulator transitions. No snapshot reset or hidden input to model."""
        start = self.state
        for a in plan.forward:
            self.state = self.edges[a, self.state]
        self.sensor.effect = self.names[self.state]
        model.predict(plan.forward, q)
        event = model.observe(self.sensor.stream(q, f"extra-{i}"))
        for a in plan.back:
            self.state = self.edges[a, self.state]
        self.sensor.effect = self.names[self.state]
        model.acknowledge(plan.back)
        if self.state != start:
            raise AssertionError("diagnostic changed the evaluation stream")
        return event

    def counterfactual(self, state, actions, q):
        for command in actions:
            state = self.edges[command, state]
        w = self.sensor
        return w.state[w.outcome(w.ids[q.state.tobytes()], self.names[state])]
