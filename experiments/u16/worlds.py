"""Hidden generators. Only numeric observations cross the learner boundary."""
from dataclasses import dataclass
import numpy as np
from hkb import Source, Sample, TheoryDesign

MECHANISMS = ("sum", "difference", "maximum", "overlap", "parallel")
FAULTS = ("stable", "none", "two", "alias", "outside", "shared", "late", "loud")
PAIRS = (("a.1", "b.1"), ("c.1", "d.1"), ("e.1", "f.1"))


@dataclass(frozen=True)
class Plan:
    menu: tuple
    first: tuple
    second: tuple
    future: tuple


def design(seed, alias):
    rng = np.random.default_rng([seed, 81])
    grid = [(i, j) for i in range(1, 21) for j in range(1, 21) if i != j]
    chosen = [grid[j] for j in rng.choice(len(grid), 32, replace=False)]
    axes = [(0, i) for i in range(1, 49)]
    menu = axes if alias else axes + chosen[:16]
    future = [(64+i, 106-(2*i % 41)) for i in range(32)]
    return Plan(tuple(menu), tuple(chosen[16:24]), tuple(chosen[24:]), tuple(future))


class World:
    def __init__(self, seed, mechanism="sum", noise=0., fault="stable", *,
                 route=0, changed=False):
        if mechanism not in MECHANISMS or fault not in FAULTS:
            raise ValueError("unknown scenario")
        self.seed, self.mechanism, self.fault = seed, mechanism, fault
        self.noise = .025 if fault == "loud" else noise
        self.size = 12 if route else 64
        self.design = TheoryDesign("apparatus-"+str(route), PAIRS, "goal.1")
        self.plan = design(seed+route*73, fault == "alias")
        frequencies = np.random.default_rng([seed, 49, int(changed)])
        count = 1+seed % 3
        self.freq = np.array([.22, .61, 1.09])[:count]+frequencies.uniform(-.075, .075, count)
        rng = np.random.default_rng([seed, 61, route])
        self.amp = rng.uniform(.55, 1.25, count)/np.sqrt(count)
        self.phase = rng.uniform(-np.pi, np.pi, count)
        self.slope = rng.choice([-1., 1.])*rng.uniform(.65, 1.35)
        self.curve = rng.uniform(.16, .33) if seed % 2 else 0.
        angles = rng.uniform(.45, 1.1, 3)
        self.mix = np.array([[[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
                             for a in angles])
        self.route = route

    def source(self, stage, i):
        # No seed, mechanism name, fault, order or response information in IDs.
        return Source(f"rig-{self.route}-{stage}-{i}", (f"chain-{self.route}-{stage}-{i}",))

    def _wave(self, n):
        return np.sin(np.asarray(n)[..., None]*self.freq+self.phase) @ self.amp

    def _signal(self, rows, stage):
        x, y = np.array(rows).T
        if self.mechanism == "parallel":
            value = self._wave(x)+self._wave(y)-self._wave(0)
        else:
            index = {"sum": x+y, "difference": abs(x-y), "maximum": np.maximum(x, y),
                     "overlap": x+y+np.minimum(x, y)}[self.mechanism]
            value = self._wave(index)
        if self.fault == "outside":
            value = value + .7*((x*y) > 0)*np.cos(.2*x*y)
        if (self.fault == "late" and stage == "test" or
                self.fault == "shared" and stage in ("A", "B", "test")):
            value = -value
        return value

    def _draw(self, rows, stage, *, target=False):
        z = self._signal(rows, stage)
        # Coordinate-indexed exogenous noise keeps paired questions comparable.
        draws = np.array([np.random.default_rng([self.seed, self.route, int(x), int(y)])
                          .normal(size=14) for x, y in rows])
        if target:
            return self.slope*z+self.curve*z*z+self.noise*draws[:, -1]
        matrices = []
        for j in range(3):
            common = draws[:, 3+j] if self.fault == "none" else z
            private = draws[:, 0 if self.fault == "two" else j]
            matrix = np.column_stack((common, 1.15*private))@self.mix[j]
            matrices.append(matrix+self.noise*draws[:, 6+2*j:8+2*j])
        return matrices

    def opening(self):
        rows = tuple((x, 0) for x in range(self.size))
        sparse = tuple(rows[i] for i in np.linspace(0, self.size-1, 8, dtype=int))
        target = Sample.read(self.source("axis", 3), sparse,
                             self._draw(sparse, "axis", target=True), mode=self.design.mode)
        return self._batch(rows, "axis"), target

    def _batch(self, rows, stage, complete=False):
        y = self._draw(rows, stage, target=True) if complete else None
        sources = [self.source(stage, i) for i in range(3+int(complete))]
        return self.design.read(sources, rows, self._draw(rows, stage), y)

    def probe(self, point, number):
        if point not in self.plan.menu:
            raise ValueError("not in the menu")
        return self._batch([point], "probe"+str(number))

    def audits(self):
        return self._batch(self.plan.first, "A", True), self._batch(self.plan.second, "B", True)

    def reveal(self):
        path = self.plan.future
        return Sample.read(self.source("test", 3), path, self._draw(path, "test", target=True),
                           mode=self.design.mode)
