"""A four-vessel simulator. Only the rig and scorer know which knob acts."""
import numpy as np
from hkb import Joint, Panel, Product, NumericalLaw
from hkb.core import digest
from ..u07.samples import cases

# Four ideal gas pressure channels, with different fixed vessel multiplicities.
NOMINAL = (("t0", "K", 300.), ("n0", "mol", 1.), ("v0", "m3", .024))
POWERS = (1, 1, -1)
LAWS = tuple(NumericalLaw(
    f"gas{i}", (), Product(8.314462618*c, "J/(mol K)",
                           tuple((k, u, p) for (k, u, _), p in zip(NOMINAL, POWERS))),
    f"P{i}", "Pa", 0., 2., (), ("nominal-model",), "1")
    for i, c in enumerate((1., 1.5, .75, 2.)))
BASES = [law.operator.evaluate([v for _, _, v in NOMINAL])[0] for law in LAWS]
CAUSAL = ("temperature", "amount", "volume")
CONTROLS = ("proxy", "meter", "pickup", "mixed", "dual", "switch", "sham", "noise")
STRESS = "blind_pickup"
KINDS = (*CAUSAL, *CONTROLS, STRESS)
ROLES = tuple(f"x{i}" for i in range(6))


def _settings(names, q):
    n = len(q)
    data = {k: (u, np.full(n, v), np.zeros(n)) for k, u, v in NOMINAL}
    for i, name in enumerate(names):
        _, unit, scale = NOMINAL[i % 3]
        values = scale*q[:, i]**POWERS[i % 3]
        # Alternate units exercise conversion of both offsets and scales.
        if i >= 3:
            unit = ("degC", "mmol", "L")[i-3]
            values = values-273.15 if i == 3 else 1000*values
        data[name] = unit, values, np.zeros(n)
    return data


def _readings(data, ratio, rng, noise=.006):
    for law, base in zip(LAWS, BASES):
        pressure = base*(ratio+noise*rng.normal(size=len(ratio)))
        data[law.head] = "Pa", pressure, np.full(len(ratio), base*noise)
    return data


class Chamber:
    """Different causal worlds share the *same* opening, not just its distribution."""
    def __init__(self, seed):
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.names = tuple(rng.permutation(ROLES).tolist())
        q = rng.uniform(.75, 1.25, (48, 6))
        q[:2, 0] = .75, 1.25
        q[:, 1:3] = q[:, :1]
        data = _readings(_settings(self.names, q), q[:, 0], rng)
        self.train = Joint(LAWS, cases(LAWS, f"open{seed}", data))
        self._cache = {}

    def _mode(self, kind, request, chain):
        # Distinguish the perturbation of a chain from the physical change.
        # The cache shares identical responses across paired methods/worlds.
        if kind == "noise":
            return "noise"
        if kind == "meter":
            if chain == "ref":
                return "fixed"
            return "drift" if request.kind == "meter" else "natural"
        if kind == "mixed" and request.kind == "meter" and chain == "work":
            return "drift"
        if request.kind == "sham" and kind == "sham":
            return "drift"
        if request.kind != "do" or kind == "proxy":
            return "natural"
        driver = CAUSAL.index(kind) if kind in CAUSAL else 0
        if kind == "dual" and request.role == self.names[1]:
            return "act"
        if request.role != self.names[driver]:
            return "natural"
        if kind == "switch" and request.witness == 1:
            return "reverse"
        if chain == "ref" and (kind == "pickup" or (kind == STRESS and request.witness == 2)):
            return "natural"
        return "act"

    def _panel(self, request, chain, mode):
        key = (request, chain, mode)
        if key in self._cache:
            return self._cache[key]
        tag = digest([self.seed, request.witness, request.kind, request.role])
        rng = np.random.default_rng(int(tag[:16], 16))
        arm = request.assignments()
        q = rng.uniform(.91, 1.09, (len(arm)//2, 6)).repeat(2, axis=0)
        q[:, 1:3] = q[:, :1]
        natural = q[:, 0].copy()
        ratio = natural
        if request.kind == "do":
            j = self.names.index(request.role)
            _, _, scale = NOMINAL[j % 3]
            q[:, j] = (arm/scale)**POWERS[j % 3]
            if mode == "act":
                ratio = q[:, j]
            elif mode == "reverse":
                ratio = 2-q[:, j]
        if mode == "drift":
            ratio = natural+.12*arm
        elif mode == "fixed":
            ratio = np.ones_like(natural)
        noise_rng = np.random.default_rng(int(tag[16:32] if chain == "work" else tag[32:48], 16))
        data = _readings(_settings(self.names, q), ratio, noise_rng, .06 if mode == "noise" else .006)
        panel = Joint(LAWS, cases(LAWS, f"{request.key}.{chain}", data))
        self._cache[key] = panel
        return panel

    def reader(self, kind):
        if kind not in (*KINDS, "persistent_pickup"):
            raise ValueError("unrecognized mechanism")

        def read(request):
            return tuple(self._panel(request, chain, self._mode(kind, request, chain))
                         for chain in ("work", "ref"))
        return read

    def test(self, kind):
        """Neither direction of prediction sees the answer as a fact."""
        rng = np.random.default_rng(self.seed+100000)
        driver = CAUSAL.index(kind)
        q = rng.uniform(.86, 1.14, (32, 6))
        data = _readings(_settings(self.names, q), q[:, driver], rng)
        role = self.names[driver]
        target = LAWS[0]
        code = f"test{self.seed}"
        forward = Panel(target, cases((target,), code, data, hide=tuple(l.head for l in LAWS)))
        inverse = Joint(LAWS, cases(LAWS, code, data, hide=(target.head, role)))
        return forward, data[target.head][1], inverse, data[role][1]
