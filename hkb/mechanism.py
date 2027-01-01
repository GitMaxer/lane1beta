"""Recover a structural model from independent clamp and release experiments."""
from dataclasses import asdict, dataclass
from itertools import combinations, product
import numpy as np
from .core import digest
from .witness import Unresolved

LIMIT = .65
DOSE = .55


@dataclass(frozen=True)
class Equation:
    node: str
    bias: float
    terms: tuple  # ((parent, ...), coefficient)

    @property
    def parents(self):
        return frozenset(k for term, _ in self.terms for k in term)

    def evaluate(self, state):
        result = self.bias
        for term, coef in self.terms:
            value = coef
            for key in term:
                value = value*state[key]
            result = result+value
        return result


def _fit(node, parents, design, response):
    terms = [*combinations(parents, 1), *combinations(parents, 2)]
    cols = {k: design[:, i] for i, k in enumerate(parents)}
    x = np.column_stack([np.ones(len(response))] +
                        [np.prod([cols[k] for k in term], axis=0) for term in terms])
    coef, _, rank, _ = np.linalg.lstsq(x, response, rcond=1e-10)
    if rank != x.shape[1]:
        raise Unresolved("insufficient_design")
    return Equation(node, float(coef[0]), tuple((term, float(c))
                    for term, c in zip(terms, coef[1:]) if abs(c) >= .055))


def _order(equations):
    remaining = {eq.node: eq for eq in equations}
    ordered = []
    while remaining:
        ready = sorted(k for k, eq in remaining.items() if not eq.parents & remaining.keys())
        if not ready:
            raise Unresolved("cycle")
        ordered.extend(remaining.pop(k) for k in ready)
    return tuple(ordered)


@dataclass(frozen=True)
class Mechanism:
    axes: tuple
    offset: tuple
    mixing: tuple
    equations: tuple  # topological order, target last

    @property
    def key(self):
        return digest(asdict(self))

    @property
    def structure(self):
        return tuple(sorted((eq.node, term) for eq in self.equations for term, _ in eq.terms))

    def ancestors(self, node):
        needed = {node}
        for eq in reversed(self.equations):
            if eq.node in needed:
                needed.update(eq.parents)
        return needed-{node}

    @property
    def mediators(self):
        relevant = self.ancestors(self.equations[-1].node)
        return tuple(sorted((x, m) for m in relevant for x in self.ancestors(m)))

    def decode(self, aux):
        # The target head is never an input to the inverse mixture.
        return (np.asarray(aux)-self.offset) @ np.linalg.pinv(self.mixing, rcond=1e-10)

    def encode(self, state):
        return self.offset + np.column_stack([state[k] for k in self.axes]) @ self.mixing

    def intervene(self, actions, factual=None):
        """Abduct noise once from the factual state, then replay in graph order."""
        if set(actions)-set(self.axes):
            raise ValueError("unknown or inactive actuator")
        old, shocks = {}, {}
        if factual is not None:
            data = np.asarray(factual, dtype=float)
            if (data.ndim != 2 or data.shape[1] != len(self.offset)+1 or not len(data)
                    or not np.isfinite(data).all()):
                raise ValueError("expected complete factual residuals")
            z = self.decode(data[:, 1:])
            old = dict(zip(self.axes, z.T))
            if np.max(abs(self.encode(old)-data[:, 1:])) > .015 or np.max(abs(z)) > 1.:
                raise Unresolved("outside_support")
            old[self.equations[-1].node] = data[:, 0]
            shocks = {eq.node: old[eq.node]-eq.evaluate(old) for eq in self.equations}
        size = len(factual) if factual is not None else 1
        state = {}
        for eq in self.equations:
            if eq.node in actions:
                v = np.asarray(actions[eq.node], dtype=float)
                if v.shape not in ((), (size,)) or not np.isfinite(v).all() or np.max(abs(v)) > LIMIT:
                    raise ValueError("dose outside tested range")
                value = np.broadcast_to(v, size)
            else:
                value = np.broadcast_to(eq.evaluate(state)+shocks.get(eq.node, 0.), size)
            if np.max(abs(value)) > 1.:
                raise Unresolved("outside_support")
            state[eq.node] = value
        return state

    def predict(self, actions, factual=None):
        return self.intervene(actions, factual)[self.equations[-1].node]


def measure(acquisition, kind, sources, rows, blocks=None):
    odd, _ = acquisition.ask(kind, sources, rows, blocks)
    if np.max(abs(odd[0]-odd[1])) > .025:
        raise Unresolved("witness_conflict")
    return odd.mean(axis=0)


def discover(acquisition, sources):
    """No access to reference responses, node count, roles or equations."""
    rig = acquisition.rig
    ports = rig.ports
    n = len(ports)
    pulses = np.vstack((np.zeros(n), np.eye(n)*LIMIT, -np.eye(n)*LIMIT))
    scan = measure(acquisition, "scan", sources, np.repeat(pulses, 6, axis=0).tolist())
    aux = scan[:, 1:].reshape(len(pulses), 6, -1).mean(axis=1)
    response = (aux[1:1+n]-aux[1+n:])/(2*LIMIT)
    norms = np.linalg.norm(response, axis=1)
    active = np.flatnonzero(norms > .03)
    if np.any((norms > .01) & (norms <= .03)):
        raise Unresolved("weak_axis")
    mix = response[active]
    axes = tuple(ports[i] for i in active)
    if len(axes) < 2 or len(axes) > min(5, mix.shape[1]) or np.linalg.cond(mix) > 20:
        raise Unresolved("rank")
    if np.max(abs(aux-aux[0]-pulses[:, active]@mix)) > .01:
        raise Unresolved("nonlinear_readout")
    model = Mechanism(axes, tuple(aux[0].tolist()), tuple(map(tuple, mix.tolist())), ())

    # Full factorial for the sink, then release one latent coordinate at a
    # time. A dummy actuator stays clamped at zero. Never use Y to decode Z.
    rows, designs, blocks = [], [], []
    for node in (rig.laws[0].head, *axes):
        parents = tuple(k for k in axes if k != node)
        design = np.repeat(list(product((-DOSE, DOSE), repeat=len(parents))), 8, axis=0)
        start = len(rows)
        for setting in design.tolist():
            assigned = dict(zip(parents, setting))
            rows.append(tuple(None if k == node else assigned.get(k, 0.) for k in ports))
        # Cross the same eight source states with all assignments in this
        # subdesign. Unit effects cancel in the factorial contrasts.
        blocks.extend(start+i%8 for i in range(len(design)))
        designs.append((node, parents, design, slice(start, len(rows))))
    observed = measure(acquisition, "release", sources, rows, blocks)
    decoded = model.decode(observed[:, 1:])
    if np.max(abs(decoded@mix+aux[0]-observed[:, 1:])) > .015:
        raise Unresolved("unexplained_channel")
    equations = []
    for node, parents, design, ix in designs:
        for i, parent in enumerate(parents):
            if np.max(abs(decoded[ix, axes.index(parent)]-design[:, i])) > .04:
                raise Unresolved("clamp_failure")
        y = decoded[ix, axes.index(node)] if node in axes else observed[ix, 0]
        equations.append(_fit(node, parents, design, y))
    target, *latent = equations
    return Mechanism(axes, model.offset, model.mixing, _order(latent)+(target,))
