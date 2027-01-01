"""Paired structural worlds. Neither equations nor noise reach the planner."""
from itertools import combinations
import numpy as np
from hkb import Joint, NumericalLaw, Packet, Product, Rig, Source
from ..u07.samples import cases

PORTS = tuple(f"p{i}" for i in range(6))
LAWS = tuple(NumericalLaw(f"channel{i}", (), Product(float(i+1), "1", (("drive", "1", 1),)),
                          f"r{i}", "1", 0., 2., (), ("nominal",), "1") for i in range(6))
KINDS = ("chain", "partial", "interaction", "cascade", "bystander")
SENSORS = ("clean", "declared", "transfer", "residual", "combined", "common", "gain",
           "pickup", "dead")
FAILURES = ("rank", "nonlinear", "drift")
STAGES = ("standard", "disconnected", "scan", "release", "transfer", "mediation", "test")


def _terms(kind):
    if kind == "interaction":
        return [{}, {}, {(0, 1): .63}, {(2,): .23}]
    if kind == "cascade":
        return [{}, {}, {(0,): .43, (1,): .41, (0, 1): .28},
                {(2,): .52, (1,): .25, (1, 2): .18}, {(3,): .22, (0,): .11}]
    c = {(0,): .46, (1,): .35, (0, 1): .30}
    y = {(2,): .215}
    if kind == "partial":
        y[(0,)] = .12
    if kind == "bystander":
        y = {(0,): .18, (1,): -.13, (0, 1): .14}
    return [{}, {}, c, y]


class World:
    def __init__(self, seed, kind="chain", sensors="clean", fault=None, switch=False, contacts=(0, 1)):
        if (kind not in KINDS or sensors not in SENSORS
                or fault not in (*FAILURES, "ghost", "upstream", "double", None)):
            raise ValueError("unknown simulation")
        self.seed, self.kind, self.sensors, self.fault = seed, kind, sensors, fault
        self.contacts = contacts
        rng = self.rng(0)
        self.terms = _terms(kind)
        n = len(self.terms)-1
        self.indices = rng.permutation(len(PORTS))[:n]
        self.axes = tuple(PORTS[i] for i in self.indices)
        for eq in self.terms:
            for term in eq:
                eq[term] *= rng.uniform(.93, 1.07)*rng.choice([-1, 1])
        self.mix = rng.normal(size=(n, 5))
        self.mix *= rng.uniform(.16, .26, (n, 1))/np.linalg.norm(self.mix, axis=1)[:, None]
        if fault == "rank":
            self.mix[-1] = self.mix[0]
        self.offset = rng.uniform(-.02, .02, 5)
        names = tuple(f"lab{seed}.{i}" for i in range(6))
        self.order = tuple(self.rng(1).permutation(names).tolist())
        self.groups = []
        if sensors in ("declared", "transfer", "combined"):
            self.groups.append(self.order[:2])
        if sensors in ("residual", "combined"):
            self.groups.append(self.order[2:4])
        if sensors == "common":
            self.groups.append(self.order)
        self.links = {pair for g in self.groups for pair in combinations(sorted(g), 2)}
        sources = tuple(Source(name, ("declared.bus",) if sensors == "declared"
                               and name in self.order[:2] else ()) for name in names)
        self.rig = Rig(f"batch{seed}", LAWS, PORTS, sources, switch)

    def rng(self, *stream):
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=stream))

    @property
    def truth(self):
        names = (*self.axes, LAWS[0].head)
        return tuple(sorted((node, tuple(sorted(self.axes[i] for i in term)))
                            for node, terms in zip(names, self.terms) for term in terms))

    @property
    def mediators(self):
        # Independent oracle for these five graphs.
        a, b, c = self.axes[:3]
        if self.kind == "bystander":
            return set()
        result = {(a, c), (b, c)}
        if self.kind == "cascade":
            result.update((x, self.axes[3]) for x in (a, b, c))
        return result

    def _signals(self, stage, settings, blocks):
        unique, ix = np.unique(blocks, return_inverse=True)
        rng = self.rng(2, STAGES.index(stage))
        shocks = rng.uniform(-.105, .105, (len(unique), len(self.terms)))[ix]
        shocks[:, -1] *= .35
        z = []
        for j, eq in enumerate(self.terms):
            value = shocks[:, j].copy()
            for term, gain in eq.items():
                value += gain*np.prod([z[i] for i in term], axis=0)
            if j == 2 and self.fault == "nonlinear":
                value += .85*z[0]**2
            if j == len(self.terms)-1:
                if self.fault == "drift" and stage in ("transfer", "mediation"):
                    value *= -1
                y = value
            else:
                do = settings[:, self.indices[j]]
                z.append(np.where(np.isnan(do), value, do))
        return np.column_stack((y, self.offset+np.array(z).T@self.mix)), z[0]

    def read(self, request):
        if request.rig != self.rig.key:
            raise ValueError("wrong rig")
        stage = request.kind
        rng = self.rng(3, STAGES.index(stage))
        if request.repeat:
            rng = self.rng(3, STAGES.index(stage), request.repeat)
        settings = np.array(request.settings, dtype=float)
        names = request.sources
        shape = (len(names), len(settings), len(LAWS))
        even = rng.normal(0., .001, shape)
        if stage == "standard":
            odd = np.full(shape, .2)
            if self.sensors == "gain":
                odd *= 1.3
            if self.sensors != "dead":
                even += .08*settings.T[:, :, None]
            if self.sensors in ("transfer", "combined"):
                even[names.index(self.order[1])] += .061*settings[:, names.index(self.order[0]), None]
        elif stage == "disconnected":
            odd = np.zeros(shape)
        else:
            signal, x = self._signals(stage, settings, request.blocks)
            if self.fault == "upstream":
                signal[:, 0] += .14*x
            odd = np.broadcast_to(signal[:, request.route], shape).copy()
            if self.fault in ("ghost", "double"):
                # The perturbation is tied to a contact, downstream of the switch.
                for slot in self.contacts[:2 if self.fault == "double" else 1]:
                    odd[:, :, slot] += .14*x
        if self.sensors == "pickup" and stage != "standard":
            odd[:, :, 0] += .13*np.nan_to_num(settings[:, self.indices[0]])
        if self.sensors in ("residual", "combined", "common"):
            drift = rng.normal(0., .035, (len(settings), 1))
            for i, name in enumerate(names):
                if name in self.groups[-1]:
                    even[i] += drift
        pair = np.stack((even+odd, even-odd))
        pair += rng.normal(0., .00065, pair.shape)
        return Packet(request, request.subjects, pair)

    def test(self):
        """64 held-out units. Only factual readings are installed in the map."""
        rng = self.rng(4)
        n = 64
        settings = np.full((2*n, len(PORTS)), np.nan)
        actions = []
        for i in range(n):
            indices = rng.choice(self.indices, size=1+i%2, replace=False)
            do = {PORTS[j]: float(rng.uniform(-.52, .52)) for j in indices}
            settings[2*i+1, indices] = list(do.values())
            actions.append(do)
        signals, _ = self._signals("test", settings, np.repeat(np.arange(n), 2))
        observed = signals[::2]+rng.normal(0., .00065, (n, len(LAWS)))
        drive = rng.uniform(.8, 1.2, n)
        data = {"drive": ("1", drive, np.zeros(n))}
        for j, law in enumerate(LAWS):
            base = (j+1)*drive
            data[law.head] = "1", (1+observed[:, j])*base, .00065*base
        batch = cases(LAWS, f"hidden{self.seed}", data)
        return Joint(LAWS, batch), actions, signals[1::2, 0]
