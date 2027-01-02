"""Private simulator with individual equations, not the learner's expression evaluator."""
import numpy as np
from hkb import LivingSetup, Source, setting
from hkb.experimental import locations
from ..u17.worlds import GROUPS, SWITCHES

SYSTEMS = {
    "line": "0LL", "loop": "LLL", "cascade": "0SS", "ring": "SSS",
    "coupled": "WTP", "donor_a": "SLW", "donor_b": "PTH",
    "copy": "SLW", "recombine": "STP", "one_new": "SWG", "two_new": "GHR",
    "alien": "STX", "steep": "STU", "sensors": "WTP", "bypass": "WTP",
    "narrow": "WTP",
}


class Circuit:
    def __init__(self, seed, kind="coupled", domain=0, *, noise=.000003):
        self.noise = noise
        self.seed, self.kind, self.domain = seed, kind, domain
        rng = np.random.default_rng([seed, domain, 78])
        self.setup = LivingSetup("circuit."+str(domain), GROUPS, SWITCHES, "readout")
        self.mix = [np.linalg.qr(rng.normal(size=(4, 4)))[0] for _ in range(3)]
        self.gains = rng.uniform(.87, 1.07, 3)*rng.choice([-1., 1.], 3)
        self.shape = rng.uniform(.9, 1.06, 3)
        order = rng.permutation(3).tolist()
        self.laws = [None]*3
        self.edges = []
        for i, code in enumerate(SYSTEMS[kind]):
            j, a, b = order[i], order[(i-1) % 3], order[(i-2) % 3]
            self.laws[j] = code, a, b
            if code != "0":
                self.edges.append((a, j))
            if code in "WTPHGR":
                self.edges.append((b, j))
        self.edges = tuple(sorted(self.edges))
        self.calibration_rows = tuple(setting(64, 64, *zip(SWITCHES, point))
            for point in rng.uniform(-.94, .94, (24, 3)).tolist())
        wide = rng.uniform(-1., 1., (48, 2))
        dense = rng.uniform(-.16, .16, (112, 2))
        points = np.vstack((wide, dense)) if kind != "narrow" else dense[:3]
        self.menu = tuple(map(tuple, points.tolist()))
        candidates = rng.choice(120*120, 88, replace=False).tolist()
        ports = [(n//120, n % 120) for n in candidates]
        def free(seq):
            return tuple(setting(x, y) for x, y in seq)
        def clamp(seq):
            return tuple(setting(x, y, (SWITCHES[i % 3], float(rng.uniform(-.96, .96))))
                         for i, (x, y) in enumerate(seq))
        self.free, self.forced = free(ports[:8]), clamp(ports[8:16])
        self.future = free(ports[16:48])
        self.test = (self.future, clamp(ports[48:64]), free(ports[64:]))
        self.initial = (.8, -.7, .6)

    def equation(self, j, z):
        code, a, b = self.laws[j]
        u, v = z[:, a], z[:, b]
        g, h = self.gains[j], self.shape[j]
        if code == "0":
            return 0.*u
        if code == "L":
            return g*.235*u
        if code == "S":
            return g*.21*u/(1+.24*h*u*u)
        if code == "P":
            return g*(.185*u+.13*h*v*v)
        if code == "W":
            return g*(.16*u-.09*u*v+.055*v**3)/(1+.135*h*v*v)
        if code == "T":
            return g*(.18*u+.10*v*v*u)/(1+.15*h*u*v)
        if code == "H":
            return g*(.11*u+.12*v+.06*u*u)/(1-.15*h*v)
        if code == "G":
            return g*(.16*u+.085*v+.05*u*v*v)/(1+.14*h*u*u+.04*v)
        if code == "R":
            return g*(.12*u-.115*v+.085*u*u*u)/(1+.125*h*u*u)
        if code == "X":
            return .12*np.sin(4.4*u)
        if code == "U":
            return .73*u
        raise ValueError("unrecognized environment")

    def state(self, rows, *, initial=None, off=None):
        ports = (np.array(locations(rows), dtype=float)-64)/64
        force = .38*np.column_stack((ports, ports.prod(axis=1)))
        held = np.full((len(rows), 3), np.nan)
        for i, (_, _, fix) in enumerate(rows):
            for name, value in fix:
                held[i, SWITCHES.index(name)] = value
        if initial is not None:
            current, results = np.array([initial]), []
            for i, base in enumerate(force):
                update = np.array([self.equation(j, current)[0] if j != off else 0.
                                   for j in range(3)])
                current = np.where(np.isnan(held[i]), base+update, held[i])[None, :]
                results.append(current[0])
            return np.array(results)
        # In-place Gauss-Seidel at equilibrium, independent of synchronous HKB solver.
        state = np.where(np.isnan(held), force, held)
        for _ in range(160):
            old = state.copy()
            for j in range(3):
                y = force[:, j]+(self.equation(j, state) if j != off else 0.)
                state[:, j] = np.where(np.isnan(held[:, j]), y, held[:, j])
            if np.max(abs(old-state)) < 1e-13:
                return state
        raise ValueError("unstable simulator")

    def survey(self, rows, stage):
        z = self.state(rows)
        noise = []
        for x, y, fix in rows:
            signature = [SWITCHES.index(k)*300000+int(round(1e5*(1+v))) for k, v in fix]
            noise.append(np.random.default_rng([self.seed, self.domain, x, y, *signature])
                         .normal(size=15))
        noise = np.array(noise)
        views = []
        for j, mixing in enumerate(self.mix):
            m = np.column_stack((z, noise[:, j]))@mixing
            m += self.noise*noise[:, 3+4*j:7+4*j]
            if j == 1 and (self.kind == "sensors" and stage == "opening"
                           or self.kind == "bypass" and stage == "B"):
                m *= -1.
            views.append(m)
        sources = tuple(Source(f"meter.{self.domain}.{stage}.{j}",
                               (f"line.{self.domain}.{stage}.{j}",)) for j in range(3))
        return self.setup.read(rows, sources, views)

    def calibration(self):
        return self.survey(self.calibration_rows, "encode")

    def measure(self, query):
        if query.purpose == "isolate":
            return self.survey(query.rows, "opening")
        if len(query.rows) != 1 or len(query.rows[0][2]) != 2 or query.rows[0][:2] != (64, 64):
            raise ValueError("expected one isolated intervention")
        fix = query.rows[0][2]
        point = tuple(v for _, v in fix)
        j = next(i for i, name in enumerate(SWITCHES) if name not in dict(fix))
        return self.survey(query.rows, f"question.{j}.{self.menu.index(point)}")

    def audits(self):
        return self.survey(self.free, "A"), self.survey(self.forced, "B")

    def reveal(self):
        return (self.state(self.future), self.state(self.test[1]),
                self.state(self.test[2], initial=self.initial))
