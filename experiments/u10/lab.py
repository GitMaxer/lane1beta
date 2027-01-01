"""Resettable hidden dynamics. No latent actuator, mechanism or label in a query."""
import numpy as np
from hkb import Packet, Rig, Source
from hkb.timeline import Schedule, Trace
from hkb.witness import Request
from ..u09.world import LAWS

KINDS = ("linear", "product", "cubic", "delayed", "multiscale")
PORTS = ("u0", "u1", "u2")
TICKS = 48


def _state(x, lag, pole):
    # Independent simulator implementation using a finite impulse convolution.
    h = (1-pole)*pole**np.arange(len(x))
    return np.pad(np.convolve(x, h)[:len(x)-lag], (lag, 0))


class Lab:
    def __init__(self, seed, kind, *, fault=None, release=0, reversal=True, bypass=False):
        if kind not in KINDS or fault not in (None, "alias", "shift", "noise", "common",
                                               "pickup", "upstream", "threshold"):
            raise ValueError("unknown scenario")
        self.seed, self.kind, self.fault, self.release = seed, kind, fault, release
        rng = self.rng(0)
        self.a, self.b, self.c = rng.permutation(3).tolist()
        self.delay = (int(rng.integers(1, 4)), int(rng.integers(1, 4)))
        self.rates = (rng.uniform(.13, .29), rng.uniform(.64, .77), rng.uniform(.3, .56))
        self.mix = rng.normal(size=(4, 5))
        self.mix *= .31/np.linalg.norm(self.mix, axis=1)[:, None]
        self.lag = int(rng.integers(1, 5))
        self.decay = rng.uniform(.32, .78)
        self.slope = rng.choice([-1., 1.])*rng.uniform(.1, .17)
        self.weight = rng.choice([-1., 1.])*rng.uniform(.20, .29)
        names = [f"run{seed}.{release}.s{i}" for i in range(6)]
        self.order = self.rng(1).permutation(6)
        self.rig = Rig(f"run{seed}.{release}", LAWS, PORTS, tuple(Source(k) for k in names))
        self.schedule = self._menu(reversal, bypass)
        self.log = []

    def rng(self, *stream):
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=stream))

    def _commands(self, rng, n, linked=False):
        waves = []
        for _ in range(n):
            hold = int(rng.integers(2, 7))
            x = np.repeat(rng.uniform(-1, 1, (TICKS//hold+1, 3)), hold, axis=0)[:TICKS]
            if linked:
                x[:, self.c] = x[:, self.b]
            waves.append(x)
        return np.array(waves)

    def _menu(self, reversal, bypass):
        rng = self.rng(2, self.release)
        opening = self._commands(rng, 4, True)
        opening[:2, :, [self.b, self.c]] = 0.
        opening[2:, :, self.a] = 0.
        frontier = self._commands(rng, 10, True)
        challenge = self._commands(rng, 16, True)
        slots = self.rng(3, self.release).choice(len(challenge), 3, replace=False)
        if self.fault != "alias":
            challenge[slots] = self._commands(rng, 3)
        audit = self._commands(self.rng(4, self.release), 2)
        return Schedule(self.rig, opening, frontier, challenge, audit, reversal, bypass)

    def _latent(self, x):
        a, b, c = x[:, self.a], x[:, self.b], x[:, self.c]
        return (_state(a, self.delay[0], self.rates[0]), _state(a, self.delay[0], self.rates[1]),
                _state(b, self.delay[1], self.rates[2]), _state(c, self.delay[1], self.rates[2]))

    def _outputs(self, x, stage):
        fast, slow, b, c = self._latent(x)
        aux = np.stack((fast, slow, b, c), axis=1) @ self.mix
        if self.fault == "shift" and stage in ("audit", "test"):
            b = -b
        product = fast*b
        if self.fault == "threshold":
            term = np.sign(product)*(abs(product) > .105)
        elif self.kind == "linear":
            term = 0.
        elif self.kind == "product":
            term = product
        elif self.kind == "cubic":
            term = fast*product
        elif self.kind == "delayed":
            term = _state(product, self.lag, self.decay)
        else:
            term = _state(slow*product, self.lag, self.decay)
        target = self.slope*fast+self.weight*term
        return np.column_stack((target, aux)), self.weight*product

    def _standard(self, q):
        rng = self.rng(5, self.release, int(q.kind == "standard"))
        shape = (6, len(q.settings), len(LAWS))
        even = rng.normal(0., .001, shape)
        odd = np.zeros(shape)
        if q.kind == "standard":
            odd += .2
            x = np.array(q.settings)
            even += .08*x.T[:, :, None]
            i, j, k, m = self.order[:4]
            even[i] += .065*x[:, j, None]
            selection = slice(None) if self.fault == "common" else [k, m]
            even[selection] += rng.normal(0., .034, (len(q.settings), 1))
        return Packet(q, q.subjects, np.stack((even+odd, even-odd)))

    def read(self, q):
        if q.rig != self.rig.key:
            raise ValueError("wrong apparatus")
        if isinstance(q, Request):
            return self._standard(q)
        self.log.append(q)
        signal, pickup = self._outputs(np.array(q.commands), q.stage)
        if self.fault == "upstream" and q.route == "primary":
            signal[:, 0] += pickup
        signal *= q.polarity
        if self.fault == "pickup" and q.route == "primary":
            signal[:, 0] += pickup
        if q.auxiliary_only:
            signal = signal[:, 1:]
        rng = self.rng(6, self.release, int(q.key[:8], 16))
        sigma = .006 if self.fault == "noise" else .00032
        measured = signal+rng.normal(0., sigma, size=(len(q.sources), *signal.shape))
        return Trace(q, q.ticks, measured)

    def hidden(self):
        x = self._commands(self.rng(7, self.release), 8)
        return x, np.array([self._outputs(w, "test")[0][:, 0] for w in x])

    def basis_correct(self, d):
        if not d.accepted:
            return False
        expected = [(self.a, 0, self.delay[0], self.rates[0]),
                    (self.a, 1, self.delay[0], self.rates[1]),
                    (self.b, 0, self.delay[1], self.rates[2]),
                    (self.c, 0, self.delay[1], self.rates[2])]
        measured = {(PORTS.index(m.port), m.order): m for m in d.basis.modes}
        if len(measured) != len(expected):
            return False
        for port, order, lag, rate in expected:
            m = measured.get((port, order))
            if not m or m.delay != lag or abs(m.decay-rate) > .05:
                return False
        core = d.basis.modes[d.accepted.core]
        return PORTS.index(core.port) == self.a and core.order == 0

    def correct(self, d):
        if not self.basis_correct(d):
            return False

        def name(i):
            m = d.basis.modes[i]
            return PORTS.index(m.port), m.order
        concept = d.accepted.concept
        if self.kind == "linear":
            return concept is None
        factors = [(self.a, 0), (self.b, 0)]
        if self.kind == "cubic":
            factors.append((self.a, 0))
        if self.kind == "multiscale":
            factors.append((self.a, 1))
        memory = self.kind in ("delayed", "multiscale")
        return bool(concept and sorted(map(name, concept.factors)) == sorted(factors)
                    and concept.delay == (self.lag if memory else 0)
                    and abs(concept.decay-(self.decay if memory else 0.)) <= .05)
