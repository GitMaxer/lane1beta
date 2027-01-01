"""Path-specific challenges, frozen-model transfer, and counterfactual memory."""
from dataclasses import dataclass, replace
from itertools import combinations, product
import numpy as np
from .core import digest
from .mechanism import Mechanism, discover, measure
from .panels import Origin
from .witness import Acquisition, Independence, Packet, Rig, Unresolved, inspect_sources


def _row(rig, actions):
    return tuple(actions.get(k) for k in rig.ports)


@dataclass(frozen=True)
class TransferCheck:
    target_rms: float
    auxiliary_rms: float
    latent_rms: float

    @property
    def passed(self):
        return self.target_rms <= .012 and self.auxiliary_rms <= .009 and self.latent_rms <= .035


def _transfer(acquisition, sources, model):
    # Test previously unseen combinations and levels on *different* chains.
    actions = [{k: d} for k in model.axes for d in (-.43, .43)]
    actions += [{a: .37, b: -.39} for a, b in combinations(model.axes, 2)]
    rows, blocks = [], []
    for action in actions:
        for _ in range(8):
            blocks.extend([len(rows)//2]*2)
            rows.extend((_row(acquisition.rig, {}), _row(acquisition.rig, action)))
    observed = measure(acquisition, "transfer", sources, rows, blocks)
    errors = []
    for action, block in zip(actions, observed.reshape(len(actions), 16, -1)):
        original, changed = block[::2], block[1::2]
        state = model.intervene(action, original)
        z = np.column_stack([state[k] for k in model.axes])
        errors.append((state[model.equations[-1].node]-changed[:, 0],
                       model.encode(state)-changed[:, 1:], z-model.decode(changed[:, 1:])))

    def worst_rms(parts):
        values = np.concatenate(parts, axis=0)
        return float(np.max(np.sqrt(np.mean(values**2, axis=0))))

    return TransferCheck(*(worst_rms(err) for err in zip(*errors)))


@dataclass(frozen=True)
class Mediation:
    cause: str
    via: str
    context: tuple
    predicted: float
    observed: float
    se: float

    @property
    def passed(self):
        return (abs(self.observed)-3*self.se > .012 and
                abs(self.observed-self.predicted)+3*self.se <= .025)


def _arms(x, m, context):
    for held in (False, True):
        for d in (-.50, .50):
            yield {**context, x: d, **({m: 0.} if held else {})}


def _contrast(y):
    return (y[..., 1]-y[..., 0])-(y[..., 3]-y[..., 2])


def _mediation(acquisition, sources, model, rng):
    experiments, rows, blocks = [], [], []
    for x, m in model.mediators:
        others = [eq.node for eq in model.equations[:-1] if eq.node != x and not eq.parents]
        choices = []
        for vals in product((0., -.5, .5), repeat=len(others)):
            context = dict(zip(others, vals))
            arms = tuple(_arms(x, m, context))
            prediction = float(_contrast(np.array([model.predict(a)[0] for a in arms])))
            choices.append((context, arms, prediction))
        selected = (max(choices, key=lambda e: abs(e[2])) if rng is None
                    else choices[rng.integers(len(choices))])
        context, arms, predicted = selected
        experiments.append((x, m, tuple(context.items()), predicted))
        for _ in range(16):
            blocks.extend([len(rows)//4]*4)
            rows.extend(_row(acquisition.rig, a) for a in arms)
    if not rows:
        return ()
    y = measure(acquisition, "mediation", sources, rows, blocks)[:, 0]
    contrasts = _contrast(y.reshape(len(experiments), 16, 4))
    return tuple(Mediation(*e, float(d.mean()), float(d.std(ddof=1)/np.sqrt(len(d))))
                 for e, d in zip(experiments, contrasts))


@dataclass(frozen=True)
class Decision:
    rig: Rig
    independence: Independence
    candidate: Mechanism | None
    transfer: TransferCheck | None
    paths: tuple
    status: str
    origin: Origin
    trace: tuple
    routes: tuple
    conflicts: int

    @property
    def key(self):
        return digest([self.rig.key, self.status, self.trace, self.routes, self.conflicts, vars(self.independence),
                       self.candidate.key if self.candidate else None,
                       None if self.transfer is None else vars(self.transfer),
                       [vars(p) for p in self.paths]])

    @property
    def accepted(self):
        return self.candidate if self.status == "conditional" else None

    @property
    def exposures(self):
        return sum(n for _, _, _, n, _ in self.trace)


def investigate(rig, read, *, seed, context="active", calibration="orthogonal",
                routing="fixed"):
    """Calibration precedes discovery. Weak diagnostics cannot issue a model."""
    if context not in ("active", "random") or calibration not in ("orthogonal", "random"):
        raise ValueError("unverified policy")
    session = Acquisition(rig, read, routing=routing, seed=seed)
    audit = inspect_sources(session, seed=seed, policy=calibration)
    candidate, transfer, paths = None, None, ()
    status = audit.status
    if status == "ready":
        try:
            candidate = discover(session, audit.discovery)
            transfer = _transfer(session, audit.audit, candidate)
            if not transfer.passed:
                status = "transfer_failed"
            else:
                rng = (np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(10,)))
                       if context == "random" else None)
                paths = _mediation(session, audit.audit, candidate, rng)
                status = "conditional" if all(p.passed for p in paths) else "path_unresolved"
        except Unresolved as e:
            status = str(e)
    return Decision(rig, audit, candidate, transfer, paths, status, session.origin,
                    tuple(session.trace), session.routes, session.conflicts)


@dataclass(frozen=True)
class Counterfactual:
    decision: str
    observation: str
    action: tuple
    factual: tuple
    predicted: tuple
    latent: tuple

    @property
    def effect(self):
        return tuple(b-a for a, b in zip(self.factual, self.predicted))


@dataclass(frozen=True)
class CausalMemory:
    """Immutable editions. Hypotheses, predictions and map facts stay separate."""
    history: tuple = ()
    excluded: frozenset = frozenset()

    @staticmethod
    def _run(rig, read, seed):
        routing = "fixed"
        if rig.switch:
            routing = "adaptive" if len(rig.laws) >= 5 else "cyclic"
        return investigate(rig, read, seed=seed, routing=routing)

    def _append(self, decision):
        if any(d.key == decision.key for d in self.history):
            return self
        return replace(self, history=self.history+(decision,))

    def learn(self, rig, read, *, seed, archive=None):
        """Optionally store the exact signed observations in a binary stream."""
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("expected a nonnegative 63-bit experiment seed")
        payloads = {}

        def capture(q):
            p = read(q)
            if archive is not None:
                payloads[q.key] = np.array(p.readings, dtype="<f8", copy=True)
            return p

        d = self._run(rig, capture, seed)
        if archive is not None:
            np.savez_compressed(archive, format_id="hkb.u09.1", rig=rig.key, seed=seed, **payloads)
        return self._append(d)

    def replay(self, rig, archive, *, expected):
        """Reissue the plan offline. Require the externally pinned decision key."""
        with np.load(archive, allow_pickle=False) as stored:
            if stored["format_id"].item() != "hkb.u09.1" or stored["rig"].item() != rig.key:
                raise ValueError("wrong archive or rig")
            pending = set(stored.files)-{"format_id", "rig", "seed"}

            def read(q):
                if q.key not in pending:
                    raise ValueError("missing or reordered experiment")
                pending.remove(q.key)
                return Packet(q, q.subjects, stored[q.key])

            d = self._run(rig, read, stored["seed"].item())
            if d.key != expected or pending:
                raise ValueError("observation archive does not reproduce the pinned decision")
        return self._append(d)

    def affected(self, source):
        return tuple(d for d in self.history if source in d.origin.groups)

    def without(self, source):
        if not self.affected(source):
            raise ValueError("unknown source")
        return replace(self, excluded=self.excluded | {source})

    def resolve(self, laws):
        laws = tuple(laws)
        matches = [d for d in self.history if d.rig.laws == laws and d.accepted
                   and not self.excluded.intersection(d.origin.groups)]
        return matches[0] if len(matches) == 1 else None

    def counterfactual(self, joint, actions):
        """One observed U07 Joint supplies the factual world, never the answer."""
        decision = self.resolve(joint.laws)
        if decision is None:
            raise Unresolved("no_unique_mechanism")
        if joint.target.blind or joint.linked or joint.settings_linked:
            raise ValueError("need a complete independent factual Joint")
        decision.origin.separate(joint.origin)
        model = decision.accepted
        target = joint.target
        observed = np.column_stack((target.ratio, joint.x))-1
        if isinstance(actions, dict):
            actions = (actions,)*len(observed)
        if (not isinstance(actions, (tuple, list)) or len(actions) != len(observed)
                or any(not isinstance(a, dict) or set(a)-set(model.axes)
                       or any(type(v) not in (int, float) for v in a.values()) for a in actions)):
            raise ValueError("expected scalar interventions for each subject")
        groups = {}
        for i, a in enumerate(actions):
            groups.setdefault(tuple(sorted(a)), []).append(i)
        state = {eq.node: np.empty(len(observed)) for eq in model.equations}
        for keys, indices in groups.items():
            batch = {k: [actions[i][k] for i in indices] for k in keys}
            for k, values in model.intervene(batch, observed[indices]).items():
                state[k][indices] = values
        prediction = (1+state[target.law.head])*np.array(target.base)
        factual = tuple(pt.assessment.observed for pt in target.points)
        latent = tuple((k, tuple(state[k].tolist())) for k in model.axes)
        interventions = tuple(tuple(sorted(a.items())) for a in actions)
        return Counterfactual(decision.key, joint.key, interventions,
                              factual, tuple(prediction.tolist()), latent)
