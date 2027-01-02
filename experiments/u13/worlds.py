"""Independent simulator. The learner receives neither field labels nor parameters."""
import numpy as np
from hkb.offspring import Archive, Evidence
from hkb.refutation import explore
from hkb.validity import Sample
from hkb.witness import Source

CASES = ("smooth", "opposite", "overlap", "step", "rare", "noise", "shift", "late", "clean")
SEEDS = range(13000, 13024)


def calibration(seed):
    rng = np.random.default_rng(seed)
    slope = rng.uniform(.25, .38)
    bias = rng.uniform(-.1, .1)
    axis = int(rng.integers(2))

    def law(x):
        return bias+slope*x[:, axis]

    def read(n, name):
        x = rng.uniform(-2, 2, (n, 2))
        return Sample.read(Source(name), x, law(x)+rng.normal(0., .0003, n))

    initial = read(48, "baseline")
    # Use U12's ordinary audited parent, without any optional discovery probe.
    def unused(index):
        raise AssertionError("calibration must not query")
    p = explore(initial, [[0., 0.]], Source("unused"), unused, cap=0)
    parent, = p.verify((read(32, "old-a"), read(32, "old-b"))).regions
    return parent, law


class World:
    def __init__(self, seed, kind):
        self.parent, law = calibration(seed)
        self.law, self.kind, self.seed = law, kind, seed
        rng = np.random.default_rng(seed+30000)
        theta = rng.uniform(0., 2*np.pi)
        self.direction = np.array([np.cos(theta), np.sin(theta)])
        self.center = self.direction[::-1]*[1., -1.]*rng.uniform(.45, .90)
        self.amplitude = rng.uniform(.020, .034)*rng.choice([-1., 1.])
        self.radius = rng.uniform(.48, .59)

    def signal(self, x, stage, rng):
        k, center, r = self.kind, self.center, self.radius
        def cap(at, radius):
            return np.maximum(0., 1.-np.sum((x-at)**2, axis=1)/radius**2)

        if k == "clean":
            z = np.zeros(len(x))
        elif k == "noise":
            z = (rng.random(len(x)) < .07)*rng.choice([-1., 1.], len(x))
        elif k == "opposite":
            step = self.direction*r
            z = cap(center+step, r)-.85*cap(center-step, r)
        elif k == "overlap":
            step = self.direction*r*.65
            z = cap(center+step, r)+.85*cap(center-step, r)
        elif k == "step":
            z = (cap(center, r) > 0).astype(float)
        elif k == "rare":
            z = cap(center, .16)
        else:
            z = cap(center, r)
            if (k == "shift" and stage >= 2) or (k == "late" and stage >= 3):
                z *= -1
        return z*self.amplitude

    def block(self, stage, size=32):
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(stage, size)))
        grid = np.indices((size, size)).reshape(2, -1).T
        x = (grid+rng.random(grid.shape))*4/size-2
        rng.shuffle(x)
        y = self.law(x)+rng.normal(0., .0003, len(x))+self.signal(x, stage, rng)
        return Evidence(Sample.read(Source(("open", "a", "b", "transfer", "final")[stage]), x, y))

    def archive(self):
        return Archive(self.parent, self.block(0))
