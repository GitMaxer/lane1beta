"""Only the simulator sees the latent axes, gate and held-out response operator."""
from dataclasses import dataclass
import numpy as np
from hkb.coordinates import Axis
from hkb.witness import Source
from goa.synthesis import Samples, Task, rows

KINDS = ("independent", "pair", "two_pairs", "switch", "smooth")
SIZES = (144, 72, 96, 72)


@dataclass(frozen=True)
class World:
    seed: int
    kind: str

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(self.kind)
        rng = self.rng(0)
        pin = str(self.seed)
        inputs = (Axis("left", pin, "line", "1", 2),
                  Axis("right", pin, "line", "1", 2, role="relation"))
        task = Task("effects", "lab", inputs, Axis("response", pin, "line", "1", 7))
        object.__setattr__(self, "task", task)
        object.__setattr__(self, "perm", rng.permutation(4))
        object.__setattr__(self, "offset", rng.uniform(-.18, .18))
        object.__setattr__(self, "gain", rng.uniform(.72, 1.24, size=4))
        object.__setattr__(self, "angles", rng.uniform(2.5, 4., size=4))

    def rng(self, stage):
        return np.random.default_rng([self.seed, KINDS.index(self.kind), stage])

    def inputs(self, stage):
        rng = self.rng(10+stage)
        bound = 1. if stage == 0 else .95
        x = rng.uniform(-bound, bound, size=(SIZES[stage], 4))
        if self.kind == "switch":
            # A change in one sensor carves out two regimes. No regime ID is supplied.
            s = x[:, self.perm[3]]
            x[:, self.perm[3]] = self.offset + s*.8 + np.sign(s)*.12
        return x

    def latent(self, x):
        a, b, c, d = x[:, self.perm].T
        g, h, k, m = self.gain
        if self.kind == "independent":
            parts = (g*a+h*b*b, k*c-m*d*d)
        elif self.kind == "pair":
            parts = (g*a*b+.2*c, h*b-k*c*c, m*d+.2*a)
        elif self.kind == "two_pairs":
            parts = (g*a*b+.3*a, h*c*d+.25*d, k*b+m*c)
        elif self.kind == "switch":
            flag = d > self.offset
            parts = (np.where(flag, g*a*b, -g*a+h*c),
                     np.where(flag, h*c+.4*b, h*b*c-.4*a))
        else:
            p, q, r, s = self.angles
            parts = (g*np.sin(p*a)+h*np.cos(q*b), k*np.cos(r*c)-m*np.sin(s*d))
        return np.column_stack(parts)

    def responses(self, x, *, novel=False):
        z = self.latent(x)
        n = 9 if novel else 7
        # New tests rotate the effects into different probes. The reference
        # distance is invariant under that rotation in the noiseless limit.
        rng = self.rng(31 if novel else 30)
        q = np.linalg.qr(rng.normal(size=(n, z.shape[1])))[0]
        return z@q.T + rng.uniform(-1., 1., size=n)

    def panel(self, stage):
        x = self.inputs(stage)
        y = self.responses(x) + self.rng(50+stage).normal(0, .002, (len(x), 7))
        ids = tuple(f"{stage}-{i}" for i in range(len(x)))
        return Samples(self.task, Source(f"meter.{self.seed}.{stage}"), ids, rows(x), rows(y))

    def layout(self):
        a, b, c, d = self.perm.tolist()
        return dict(independent=[set()], pair=[{tuple(sorted((a, b)))}],
                    two_pairs=[{tuple(sorted((a, b))), tuple(sorted((c, d)))}],
                    switch=[{tuple(sorted((b, c)))}, {tuple(sorted((a, b)))}],
                    smooth=[set()])[self.kind]
