"""Private experimental worlds. Only Event objects and command counts reach fitting."""

from dataclasses import dataclass

import numpy as np

from ..active_causality.observations import Reading, Receipt, Request
from ..active_causality.world import sensors
from .separation import Event

TRAIN = 768
AUDIT = 64
TEST = 160
WINDOWS = (64, 96, 160, 256)

# A and B have identical sensor outputs and different future consequences.
CYCLE = (1, 2, 0)
SWAP = (2, 1, 0)
BACK = (2, 0, 1)
TRIPLE = (CYCLE, SWAP)
BINARY = ((1, 0), (0, 0))
FOREIGN = (CYCLE, BACK)


@dataclass(frozen=True)
class Mechanism:
    actions: tuple = TRIPLE
    parent: int | None = None
    phase: int | None = None

    def bit(self, state):
        return int(state == len(self.actions[0]) - 1)


def mechanisms(scenario):
    root, small = Mechanism(), Mechanism(BINARY)
    if scenario == "independent":
        return root, root, root, small
    if scenario == "decoy":
        return Mechanism(FOREIGN), Mechanism(FOREIGN), Mechanism(FOREIGN), small
    if scenario == "chain":
        return root, Mechanism(parent=0, phase=0), Mechanism(parent=1, phase=1), small
    if scenario == "feedback":
        return Mechanism(parent=1), Mechanism(parent=0), root, small
    if scenario == "wide":
        return (root,) * 7 + (small,)
    if scenario in ("target", "foreign"):
        return (
            small,
            Mechanism(parent=2, phase=1),
            Mechanism(FOREIGN) if scenario == "foreign" else root,
            Mechanism(parent=2, phase=0),
        )
    raise ValueError("unrecognized sandbox")


class World:
    def __init__(self, seed, scenario, kind="synthetic", folder=None):
        self.spec = mechanisms(scenario)
        n = len(self.spec)
        dest = scenario in ("target", "foreign")
        env = seed + int(dest) * 500_000
        rng = np.random.default_rng(env + 17)
        self.wiring = tuple((int(x) // 2, int(x) % 2) for x in rng.permutation(2 * n))
        self.start = tuple(int(rng.integers(len(p.actions[0]))) for p in self.spec)
        self.polarity = rng.integers(2, size=n)
        self.columns = rng.permutation(n)
        self.bias = rng.normal(size=64) * 0.07
        if kind == "synthetic":
            # Shared sensors, nonorthogonal loadings. No visible process axes.
            self.axes = rng.normal(size=(n, 64)) / 8
            self.axes += rng.normal(size=64) / 14
            self.table = None
        else:
            if n != 4:
                raise ValueError("native sensor supports four counts")
            raw = sensors(folder, seed, kind)
            scale = np.sqrt(np.mean(np.sum((raw - raw.mean(0)) ** 2, axis=1)))
            self.table = (raw - raw.mean(0)) / scale
        self.commands = tuple(
            map(
                int,
                np.random.default_rng(env + 75).integers(
                    2 * n, size=TRAIN + AUDIT + TEST
                ),
            )
        )
        self.rng = np.random.default_rng(env + 912)
        self.prefix = f"{rng.integers(2**62):016x}-"
        self.states = [self.start]
        for a in self.commands:
            self.states.append(self.step(self.states[-1], a))
        self.signals = np.stack([self.signal(s) for s in self.states])

    @property
    def groups(self):
        return tuple(
            tuple(i for i, (p, _) in enumerate(self.wiring) if p == j)
            for j in range(len(self.spec))
        )

    @property
    def links(self):
        return {(p.parent, i) for i, p in enumerate(self.spec) if p.parent is not None}

    def step(self, state, button):
        i, slot = self.wiring[button]
        rule = self.spec[i]
        move = rule.actions[slot]
        if rule.parent is not None and slot == 1:
            j = rule.parent
            active = (
                self.spec[j].bit(state[j]) == 1
                if rule.phase is None
                else state[j] == rule.phase
            )
            if active:
                move = BACK
        return state[:i] + (move[state[i]],) + state[i + 1 :]

    def advance(self, state, word):
        for a in word:
            state = self.step(state, a)
        return state

    def signal(self, state):
        bits = np.array([p.bit(v) for p, v in zip(self.spec, state, strict=True)])
        bits = (bits ^ self.polarity)[self.columns]
        if self.table is not None:
            code = int((bits * 3) @ np.array([64, 16, 4, 1]))
            return self.table[code] + self.bias
        return self.bias + bits @ self.axes

    def observations(self):
        """One paired trial per acknowledged command. Common drift, repeated reports."""
        events = []
        for t, button in enumerate(self.commands[: TRAIN + AUDIT]):
            if t == TRAIN:
                self.start_audit = self.rng.bit_generator.state
            x, y = self.signals[t : t + 2]
            events.append(self.measure(button, x, y, self.prefix + str(t), self.rng))
        return events[:TRAIN], events[TRAIN:]

    @staticmethod
    def measure(button, x, y, group, rng):
        request = Request(button, x, (-1, -1, -1))
        drift = rng.normal(size=64) * 0.025
        failed = rng.random() < 0.045
        corrupt = rng.random() < 0.22
        channels = []
        for j in range(3):
            std = 0.085 if failed or (j == 2 and corrupt) else 0.0012
            report = Reading(
                str(j),
                y + drift + rng.normal(size=64) * std,
                x + drift + rng.normal(size=64) * 0.0012,
            )
            channels.extend([report] * (5 if j == 2 else 1))
        receipt = Receipt(group, request, tuple(channels))
        return Event.read(receipt)

    def fork(self, words):
        """Same pre-audit state on every copy. Match noise by total trial position."""
        rng = np.random.default_rng()
        rng.bit_generator.state = self.start_audit
        branches = []
        count = 0
        for word in words:
            state = self.states[TRAIN]
            branch = []
            for a in word:
                other = self.step(state, a)
                branch.append(
                    self.measure(
                        a,
                        self.signal(state),
                        self.signal(other),
                        self.prefix + "probe-" + str(count),
                        rng,
                    )
                )
                state = other
                count += 1
            branches.append(branch)
        if count != AUDIT:
            raise AssertionError("unequal audit costs")
        return branches
