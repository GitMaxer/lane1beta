"""Hidden surfaces. Both model construction and question selection are label blind."""
import numpy as np
from hkb.strategy import ExperienceBook, options, train_episode
from hkb.offspring import Evidence
from hkb.validity import Sample
from hkb.witness import Source
from ..u14.operators import Surface

TRAINING = ("gaussian", "ring", "flat", "shelf", "lens", "overlap", "late", "noise")
CASES = ("gaussian", "ring", "flat", "shelf", "lens", "overlap", "late", "noise",
         "tilted", "notch")


class Field(Surface):
    def signal(self, x, stage, rng):
        if self.kind not in ("shelf", "lens", "tilted", "notch"):
            return super().signal(x, stage, rng)
        u, v = (x-self.center).T/self.radius
        c, s = self.direction
        p, q = (c*u+s*v)/self.widths[0], (-s*u+c*v)/self.widths[1]
        a, b = p/1.5, q/1.5
        if self.kind == "shelf":
            shape = np.maximum(0., 1-a**4-b**4)
        elif self.kind == "lens":
            shape = 1/(1+a**4+b**4)
        elif self.kind == "tilted":
            shape = np.exp(-(a*a+(b-.45*a*a)**2))
        else:
            shape = np.exp(-(a*a+b*b))*(abs(a+.2*b) > .25)
        return self.amplitude*shape

    def selection(self):
        rng = self.rng_for(5)
        grid = np.indices((32, 32)).reshape(2, -1).T
        x = (grid+rng.random(grid.shape))/8-2
        rng.shuffle(x)
        y = self.law(x)+rng.normal(0., .0003, len(x))+self.signal(x, 0, rng)
        return Evidence(Sample.read(Source(self.prefix+"selection"), x, y))

    def rng_for(self, *stream):
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=stream))


def experience(seed, kind):
    w = Field(seed, kind)
    plan = options(w.archive(), w.selection())
    record = train_episode(plan, (w.block(1), w.block(2)), w.block(3), w.block(4), seed=seed+9)
    return record


def train():
    return ExperienceBook(tuple(experience(seed, TRAINING[i % len(TRAINING)])
                                for i, seed in enumerate(range(15000, 15032))))
