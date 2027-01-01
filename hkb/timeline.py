"""Sequential challenges to rival dynamic explanations, prior to publication."""
from dataclasses import dataclass, replace
from hashlib import sha256
import numpy as np
from .core import digest
from .panels import Origin
from .temporal import Basis, Concept, Explanation, infer_basis, rms
from .reform import Contrast, compose, extend_contrasts, select
from .theories import FIT, Search, choose, exploration, grow, primitive
from .witness import Acquisition, Independence, Rig, Unresolved, inspect_sources


def _waves(batch, width):
    x = np.asarray(batch, dtype=float)
    if (x.ndim != 3 or x.shape[2] != width or x.shape[1] < 16 or not x.size
            or not np.isfinite(x).all() or np.max(abs(x)) > 1):
        raise ValueError("invalid bounded waveform menu")
    return tuple(tuple(map(tuple, wave)) for wave in x.tolist())


@dataclass(frozen=True)
class Schedule:
    rig: Rig
    opening: tuple
    frontier: tuple
    challenges: tuple
    audits: tuple
    reversal: bool = True
    bypass: bool = False
    revision: tuple = ()

    def __post_init__(self):
        if type(self.reversal) is not bool or type(self.bypass) is not bool:
            raise ValueError("expected physical capability flags")
        for field in ("opening", "frontier", "challenges", "audits"):
            object.__setattr__(self, field, _waves(getattr(self, field), len(self.rig.ports)))
        menus = (self.opening, self.frontier, self.challenges, self.audits)
        if len(self.revision):
            fresh = _waves(self.revision, len(self.rig.ports))
            if set(fresh) & set(sum(menus, ())) or len(set(fresh)) != len(fresh):
                raise ValueError("reformulation requires fresh episodes")
            object.__setattr__(self, "revision", fresh)
            menus += (fresh,)
        else:
            object.__setattr__(self, "revision", ())
        if len({len(m[0]) for m in menus}) != 1 or len(self.audits) < 2:
            raise ValueError("need aligned reset durations and two audits")
        all_waves = sum(menus, ())
        pulses = np.zeros((len(self.rig.ports), len(self.opening[0]), len(self.rig.ports)))
        pulses[:, 0] = np.eye(len(self.rig.ports))
        reserved = _waves(np.concatenate((pulses, -pulses)), len(self.rig.ports))
        if set(reserved).intersection(all_waves) or len(set(all_waves)) != len(all_waves):
            raise ValueError("discovery, refutation and audit require distinct histories")


@dataclass(frozen=True)
class Wave:
    rig: str
    stage: str
    sources: tuple
    commands: tuple
    polarity: int
    route: str
    auxiliary_only: bool

    @property
    def key(self):
        return digest(vars(self))

    @property
    def ticks(self):
        key = self.key
        return tuple(f"{key}.{i}" for i in range(len(self.commands)))


@dataclass(frozen=True)
class Trace:
    executed: Wave
    ticks: tuple
    values: np.ndarray  # source, time, normalized head


class _Session:
    def __init__(self, schedule, read, seed):
        self.schedule = schedule
        self.acquisition = Acquisition(schedule.rig, read)
        self.independence = inspect_sources(self.acquisition, seed=seed)
        self.read = read
        self.bias = []
        self.visited = set()

    def _record(self, wave):
        key = wave.key
        if key in self.visited:
            raise ValueError("duplicated evidence")
        self.visited.add(key)
        packet = self.read(wave)
        if packet.executed != wave or packet.ticks != wave.ticks:
            raise ValueError("wrong time order, route, polarity, source or intervention")
        rig = self.schedule.rig
        x = np.array(packet.values, dtype="<f8", order="C", copy=True)
        if (x.shape != (len(wave.sources), len(wave.commands),
                       len(rig.laws)-int(wave.auxiliary_only)) or not np.isfinite(x).all()):
            raise ValueError("invalid waveform answer")
        stamp = digest([key, sha256(x.tobytes()).hexdigest()])
        a = self.acquisition
        a.origin = a.origin.separate(Origin(frozenset(), frozenset(packet.ticks), frozenset([stamp])))
        a.trace.append((wave.stage, key, stamp, len(wave.commands), len(wave.sources)))
        if np.max(abs(x[0]-x[1])) > .01:
            raise Unresolved("source_disagreement")
        return x.mean(axis=0)

    def episode(self, stage, commands):
        s = self.schedule
        sources = self.independence.audit if stage == "audit" else self.independence.discovery

        def exposure(polarity, route="primary"):
            return self._record(Wave(s.rig.key, stage, sources, commands, polarity,
                                     route, stage == "impulse"))
        plus = exposure(1)
        if s.reversal:
            minus = exposure(-1)
            signal = (plus-minus)/2
            self.bias.append((stage, rms((plus+minus)/2)))
        else:
            signal = plus
        if s.bypass:
            other = exposure(1, "bypass")
            if rms(signal-other) > FIT:
                raise Unresolved("upstream_conflict")
        return signal

    def batch(self, stage, histories):
        return np.array([self.episode(stage, cmd) for cmd in histories])

    def impulses(self):
        n = len(self.schedule.rig.ports)
        contrasts = []
        for port in range(n):
            pulse = np.zeros((len(self.schedule.opening[0]), n))
            pulse[0, port] = 1.
            high, low = self.batch("impulse", _waves([pulse, -pulse], n))
            contrasts.append((high-low)/2)
        return np.asarray(contrasts)


@dataclass(frozen=True)
class Inquiry:
    rig: Rig
    independence: Independence
    basis: Basis | None
    original: Explanation | None
    surprises: tuple
    search: Search | None
    question: int | None
    errors: tuple
    survivors: tuple
    audit_errors: tuple
    bias: tuple
    status: str
    origin: Origin
    trace: tuple
    recalled: tuple
    instant: tuple
    reconsidered: Search | None
    new_questions: tuple
    consulted: tuple = ()  # screened search log, separate from admitted dependencies

    @property
    def accepted(self):
        return self.survivors[0] if self.status == "conditional" else None

    @property
    def key(self):
        versions = [m.key(self.basis) for m in self.search.alternatives] if self.search else []
        record = [self.rig.key, self.trace, self.status, self.recalled, versions,
                  [m.key(self.basis) for m in self.survivors]]
        if self.consulted:
            record.append(self.consulted)
        return digest(record)

    @property
    def shared_bias(self):
        return max((e for _, e in self.bias), default=0.) > FIT

    def envelope(self, commands):
        """Diagnostic interval of surviving hypotheses, not a released fact."""
        if not self.survivors or self.status not in ("ambiguous", "indistinguishable", "conditional"):
            raise Unresolved("no_surviving_model")
        states = self.basis.project(commands)
        forecasts = np.array([m.predict(states) for m in self.survivors])
        return np.min(forecasts, axis=0), np.max(forecasts, axis=0)

    def forecast(self, commands):
        if not self.accepted:
            raise Unresolved(self.status)
        return self.accepted.predict(self.basis.project(commands))

    def read(self, panel, commands):
        """Scenario on an ordered, target-masked baseline from U07."""
        if not panel.blind or panel.law != self.rig.laws[0]:
            raise ValueError("expected the matching masked target")
        self.origin.separate(panel.origin)
        ratio = self.forecast([commands])[0]
        if len(ratio) != len(panel.base):
            raise ValueError("one command per ordered subject required")
        return np.asarray(panel.base)*(1+ratio)


def inquire(schedule, read, *, seed, policy="active", depth=3, prior=(), reform="active"):
    """Counterexamples gate composition but never enter subsequent regression."""
    if (policy not in ("first", "random", "active")
            or reform not in ("active", "random", "fixed", "stop", "exhaustive",
                              "screened", "screened_full")
            or type(depth) is not int or depth not in range(4)
            or type(seed) is not int or seed < 0):
        raise ValueError("unknown experiment policy, vocabulary or seed")
    s = _Session(schedule, read, seed)
    rig = schedule.rig
    basis = original = search = question = None
    surprises, errors, audits, survivors, recalled = [], (), [], (), ()
    status = s.independence.status
    instant = ()
    reconsidered, new_questions = None, ()
    dependencies, consulted = [], ()
    prior = tuple(prior)
    proposals, transforms = {}, {}
    try:
        if status != "ready":
            raise Unresolved(status)
        basis = infer_basis(rig.ports, s.impulses())
        y = s.batch("opening", schedule.opening)
        histories = list(schedule.opening)
        observations = list(y)
        original = primitive(basis.project(histories), y[:, :, 0])
        ranked = exploration(basis, schedule.opening, schedule.frontier)
        for i in ranked[:2]:
            episode = schedule.frontier[i]
            prediction = original.predict(basis.project([episode]))[0]
            actual = s.episode("frontier", episode)
            surprises.append((i, rms(prediction-actual[:, 0])))
            histories.append(episode)
            observations.append(actual)
        states = basis.project(histories)
        target = np.asarray(observations)[:, :, 0]
        raw = np.asarray(histories).reshape(target.size, -1)
        instantaneous = np.column_stack((np.ones(target.size), raw))
        instant = tuple(np.linalg.lstsq(instantaneous, target.ravel(), rcond=1e-10)[0].tolist())
        for d in prior:
            if (not d.accepted or not isinstance(d.accepted.concept, (Concept, Contrast))
                    or d.rig.ports != rig.ports or d.rig.laws != rig.laws):
                continue
            # The frozen parent law is shared. Its provenance must not be
            # reused by an instrument (Rig enforces that separately).
            groups = frozenset(g for law in rig.laws for g in law.sources)
            now = s.acquisition.origin
            d.origin.separate(Origin(now.groups-groups, now.subjects, now.facts))
            if isinstance(d.accepted.concept, Contrast):
                transforms[d.key] = (d.accepted.concept.operation, d.origin)
                continue
            concept = d.accepted.concept.rebind(d.basis, basis)
            if concept:
                proposals[d.key] = concept
                dependencies.append(d.origin)
        recalled = tuple(sorted(proposals))
        search = grow(states, target, original, depth=depth, prior=tuple(proposals.values()))
        survivors = search.alternatives
        if not survivors:
            raise Unresolved("outside_vocabulary")
        if len(survivors) > 1:
            if policy == "first":
                survivors = survivors[:1]
            else:
                pool = basis.project(schedule.challenges)
                question = choose(pool, survivors, seed, policy)
                if question is None:
                    raise Unresolved("indistinguishable")
                predictions = [m.predict(pool[question:question+1])[0] for m in survivors]
                actual = s.episode("refute", schedule.challenges[question])
                errors = tuple(rms(p-actual[:, 0]) for p in predictions)
                survivors = tuple(m for m, e in zip(survivors, errors) if e <= FIT)
                if not survivors and schedule.revision and reform != "stop":
                    rivals = search.alternatives
                    menu = basis.project(schedule.revision)
                    new_questions = select(menu, rivals, reform, seed)
                    fresh = s.batch("reform", [schedule.revision[i] for i in new_questions])
                    # Only opening, frontier and new measurements enter this fit.
                    # The prior refutation and all audit outcomes stay out.
                    extended = np.concatenate((states, menu[list(new_questions)]))
                    larger = np.concatenate((target, fresh[:, :, 0]))
                    reconsidered = (grow(extended, larger, original, depth=depth)
                                    if reform == "fixed" else compose(extended, larger, rivals))
                    if reconsidered.family == "contrast" and not reconsidered.alternatives:
                        if reform in ("exhaustive", "screened_full"):
                            ops = ("square", "cube", "absolute")
                        else:
                            ops = tuple(op for op, _ in transforms.values())
                            recalled = tuple(sorted((*recalled, *transforms)))
                            dependencies.extend(origin for _, origin in transforms.values())
                        reconsidered = extend_contrasts(
                            extended, larger, rivals, reconsidered, ops,
                            screened=reform in ("screened", "screened_full"))
                    survivors = reconsidered.alternatives
                if len(survivors) != 1:
                    raise Unresolved("ambiguous" if survivors else "refuted")
        # No model or parameter is chosen using these answers.
        for commands in schedule.audits:
            states = basis.project([commands])
            predicted = survivors[0].predict(states)[0]
            measured = s.episode("audit", commands)
            audits.append((rms(predicted-measured[:, 0]),
                           basis.decode_error([commands], measured[None, :, 1:])))
        if any(max(check) > FIT for check in audits):
            raise Unresolved("audit_failed")
        status = "conditional" if schedule.reversal or schedule.bypass else "unverified_frontend"
    except Unresolved as exc:
        status = str(exc)
    if reform == "screened":
        # Unsuccessful search branches remain traceable but do not support
        # the winning prediction. Bind one deterministic provider per template.
        consulted, recalled, dependencies = recalled, (), []
        if status == "conditional":
            term = survivors[0].concept
            owners = set()
            if reconsidered and reconsidered.family == "filtered_contrast":
                owners.add(min(k for k, (op, _) in transforms.items() if op == term.operation))
            if search.family == "recalled":
                parts = (term.primary, term.rival) if isinstance(term, Contrast) else (term,)
                for part in parts:
                    owners.add(min(k for k, c in proposals.items() if
                                   (len(c.factors), c.delay, c.decay) ==
                                   (len(part.factors), part.delay, part.decay)))
            recalled = tuple(sorted(owners))
            dependencies = [d.origin for d in prior if d.key in owners]
    return Inquiry(rig, s.independence, basis, original, tuple(surprises), search, question,
                   errors, survivors, tuple(audits), tuple(s.bias), status,
                   s.acquisition.origin.merge(*dependencies), tuple(s.acquisition.trace),
                   recalled, instant, reconsidered, new_questions, consulted)


@dataclass(frozen=True)
class TemporalMemory:
    """Conditional dynamic laws and their dependencies, outside the fact map."""
    history: tuple = ()
    excluded: frozenset = frozenset()
    monitors: tuple = ()

    def affected(self, group):
        return tuple(d for d in self.history+self.monitors if group in d.origin.groups)

    def without(self, group):
        if not self.affected(group):
            raise ValueError("unknown source")
        return replace(self, excluded=self.excluded | {group})

    def resolve(self, rig):
        eligible = [d for d in self.history if d.rig.key == rig.key and d.accepted
                    and not self.excluded.intersection(d.origin.groups)]
        return eligible[0] if len(eligible) == 1 else None

    def learn(self, schedule, read, *, seed, transfer=False, screened=False):
        if type(screened) is not bool or screened and not transfer:
            raise ValueError("screened search requires enabled transfer")
        prior = ()
        if transfer:
            prior = tuple(d for d in self.history if self.resolve(d.rig) is d
                          and d.rig.key != schedule.rig.key)
        learned = inquire(schedule, read, seed=seed, prior=prior,
                          reform="screened" if screened else "active")
        if any(d.key == learned.key for d in self.history):
            return self
        return replace(self, history=self.history+(learned,))

    def forecast(self, rig, commands):
        d = self.resolve(rig)
        if not d:
            raise Unresolved("no_unique_temporal_law")
        return d.forecast(commands)

    def monitor(self, rig, schedule, read, *, seed):
        from .innovations import detect_innovation
        parent = self.resolve(rig)
        if not parent:
            raise Unresolved("no_unique_temporal_law")
        result = detect_innovation(parent, schedule, read, seed=seed)
        if any(m.key == result.key for m in self.monitors):
            return self
        return replace(self, monitors=self.monitors+(result,))

    def predict_masked(self, rig, joint, commands):
        parent = self.resolve(rig)
        eligible = [m for m in self.monitors if parent and m.parent == parent.key
                    and m.status == "predictive" and not self.excluded.intersection(m.origin.groups)]
        if len(eligible) != 1:
            raise Unresolved("no_unique_predictor")
        return eligible[0].read(self, joint, commands)

    def definitions(self, rig):
        d = self.resolve(rig)
        if not d:
            return {}
        result = {m.key: m for m in d.basis.modes}
        term = d.accepted.concept
        if term:
            if isinstance(term, Contrast):
                raw = replace(term, delay=0, decay=0.)
                for part in (term.primary, term.rival, raw):
                    result[part.key(d.basis)] = part
            result[term.key(d.basis)] = term
        return result
