"""Private simulator. No coefficient, seed, rank or graph enters discovery."""
import numpy as np
from hkb import LivingSetup, Sample, Source, setting
from hkb.experimental import locations

GROUPS = tuple(tuple(f"v{i}.{j}" for j in range(4)) for i in range(3))
SWITCHES = ("port-a", "port-b", "port-c")
KINDS = ("chain", "fork", "triangle")
FAMILIES = ("sum", "gap", "max", "overlap", "parallel")


class Lab:
    def __init__(self, seed, rank=3, kind="chain", *, fault="", domain="", short=False,
                 noise=.00004):
        self.seed, self.rank, self.fault = seed, rank, fault
        self.route, self.short = int(bool(domain)), short
        self.setup = LivingSetup("lab-"+str(self.route), GROUPS, SWITCHES, "goal")
        rng = np.random.default_rng([seed, self.route, 10])
        self.noise = noise
        self.active = tuple(sorted(rng.choice(3, rank, replace=False).tolist()))
        self.names = tuple(SWITCHES[i] for i in self.active)
        perm = rng.permutation(rank)
        self.edges = np.zeros((rank, rank))
        for i in range(1, rank):
            self.edges[perm[0 if kind == "fork" else i-1], perm[i]] = (
                rng.choice([-1., 1.])*rng.uniform(.32, .64))
        if rank == 3 and kind == "triangle":
            self.edges[perm[0], perm[2]] = .38
        self.mix = [np.linalg.qr(rng.normal(size=(4, 4)))[0] for _ in range(3)]
        self.linear = rng.choice([-1., 1.], size=rank)*rng.uniform(.45, .87, rank)
        self.interaction = rng.uniform(.12, .23)
        self.functions, self.forms = [], []
        for j in range(rank):
            key = (j+1) % rank if self.route else j
            fresh = domain == "foreign" or (domain == "partial" and j == 0)
            frequencies = np.random.default_rng([seed, key, int(fresh), 19])
            count = 1 if domain == "partial" and j == 0 else (3 if key == 0 else key)
            omega = np.array([.22, .58, .96])[:count]+frequencies.uniform(-.075, .075, count)
            if domain == "near":
                omega += .001
            if domain in ("double", "partial") and not fresh:
                omega *= 2
            amplitude = rng.uniform(.42, .78, count)/np.sqrt(count)
            phase = rng.uniform(-np.pi, np.pi, count)
            self.functions.append((omega, amplitude, phase))
            self.forms.append(FAMILIES[(seed+j*2+self.route) % len(FAMILIES)])
        points = [(a, b) for a in range(1, 24) for b in range(1, 24) if a != b]
        ids = rng.choice(len(points), 80, replace=False)
        self.menu = tuple(points[i] for i in ids[:64])
        if fault == "axes":
            self.menu = tuple((0, i) for i in range(1, 65))
        self.a = tuple(setting(*points[i]) for i in ids[64:72])
        self.b = self._fixed([points[i] for i in ids[72:]])
        self.future = tuple(setting(64+i, 106-(2*i % 41)) for i in range(32))
        self.counter = self._fixed([(75+i, 91-i) for i in range(16)])

    def _fixed(self, points):
        return tuple(setting(x, y, *[(self.names[(i+j) % self.rank], (-1)**(i+j)*(.4+.02*i))
                                     for j in range(min(2, self.rank))])
                     for i, (x, y) in enumerate(points))

    def source(self, stage, index):
        suffix = f"{self.route}.{stage}.{index}"
        return Source("meter."+suffix, ("chain."+suffix,))

    def external(self, rows):
        x, y = np.array(locations(rows)).T
        values = []
        for form, (omega, magnitude, phase) in zip(self.forms, self.functions):
            def wave(t):
                return np.sin(np.asarray(t)[..., None]*omega+phase)@magnitude
            if form == "parallel":
                value = wave(x)+wave(y)-wave(0)
            else:
                index = {"sum": x+y, "gap": abs(x-y), "max": np.maximum(x, y),
                         "overlap": x+y+np.minimum(x, y)}[form]
                value = wave(index)
            values.append(value)
        return np.column_stack(values)

    def state(self, rows, *, reverse=None, cut=None):
        f = self.external(rows)
        if reverse is not None:
            f[:, reverse] *= -1
        edges = self.edges.copy()
        if cut is not None:
            edges[cut] = 0.
        # Independent structural simulator: solve a linear system with the
        # clamped equations replaced. No learned graph solver is used.
        z = []
        for raw, (_, _, fix) in zip(f, rows):
            mat = np.eye(self.rank)-edges.T
            forcing = raw.copy()
            for name, value in fix:
                if name not in self.names:
                    continue
                j = self.names.index(name)
                if self.fault == "duplicate" and j == 1:
                    j = 0
                mat[j] = np.eye(self.rank)[j]
                forcing[j] = value
                if self.fault == "coupled" and j == 0:
                    forcing[1] += .35*value
            z.append(np.linalg.solve(mat, forcing))
        return np.array(z)

    def randoms(self, rows):
        values = []
        for x, y, fix in rows:
            signature = [SWITCHES.index(k)*10000+int(round(1000*(2+v))) for k, v in fix]
            random = np.random.default_rng([self.seed, self.route, x, y, *signature])
            values.append(random.normal(size=25))
        return np.array(values)

    def goal(self, rows, **changes):
        z = self.state(rows, **changes)
        return z@self.linear + self.interaction*z[:, 0]*z[:, -1]+self.noise*self.randoms(rows)[:, -1]

    def read(self, rows, stage, *, complete=False):
        z = self.state(rows)
        random = self.randoms(rows)
        views = []
        for k, mixing in enumerate(self.mix):
            private = random[:, 4*k:4*k+4-self.rank]
            signals = np.column_stack((z, private))
            if self.fault == "empty":
                signals = random[:, 4*k:4*k+4]
            values = signals@mixing+self.noise*random[:, 12+4*k:16+4*k]
            if self.fault == "bypass" and stage == "B" and k == 1:
                values *= -1
            views.append(values)
        sources = tuple(self.source(stage, i) for i in range(3+int(complete)))
        return self.setup.read(rows, sources, views, self.goal(rows) if complete else None)

    def opening(self):
        rows = tuple(setting(i, 0) for i in range(16 if self.short else 64))
        cal = tuple(rows[i] for i in np.linspace(0, len(rows)-1, 16, dtype=int))
        return self.read(rows, "opening"), Sample.read(self.source("opening", 3), locations(cal),
                                                       self.goal(cal), mode=self.setup.mode)

    def measure(self, question):
        x, y, fix = question.rows[0]
        if question.purpose == "separate_laws" and (len(question.rows) != 1
                or fix or (x, y) not in self.menu):
            raise ValueError("outside the menu")
        stage = question.purpose+f".{x}.{y}"
        return self.read(question.rows, stage)

    def audits(self):
        return self.read(self.a, "A", complete=True), self.read(self.b, "B", complete=True)
