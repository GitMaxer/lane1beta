"""Competing explanations for a measured collision. No synthesis of observations."""
from dataclasses import asdict, dataclass, replace
from math import log2
from .core import _names, digest
from .measurement import Collision, Expansion, MeasurementMap, NumericalLaw, _number


@dataclass(frozen=True)
class Probe:
    name: str
    question: str
    yes: tuple   # P(yes | cause), ordered like Collision.hypotheses
    cost: float = 1.

    def __post_init__(self):
        _names(self.name, self.question)
        if type(self.yes) is not tuple or len(self.yes) != len(Collision.hypotheses):
            raise ValueError("one likelihood per cause required")
        _number(self.cost, *self.yes)
        if self.cost <= 0 or not all(0 < p < 1 for p in self.yes):
            raise ValueError("invalid test cost or likelihood")


@dataclass(frozen=True)
class Evidence:
    collision: str
    probe: str
    answer: bool | None
    groups: tuple
    release: str

    def __post_init__(self):
        if (type(self.groups) is not tuple or not self.groups
                or self.answer is not None and type(self.answer) is not bool):
            raise ValueError("need provenance and a boolean answer or abstention")
        _names(self.collision, self.probe, self.release, *self.groups)


def _entropy(p):
    return -p*log2(p)-(1-p)*log2(1-p) if 0 < p < 1 else 0.


class Investigation:
    """Conditional independence is assumed only for disjoint declared sources."""
    def __init__(self, collision, probes):
        if not isinstance(collision, Collision) or collision.status != "collision":
            raise ValueError("expected an actual collision")
        self.collision = collision
        self.key = collision.key
        self.probes = tuple(probes)
        if not self.probes or len({p.name for p in self.probes}) != len(self.probes):
            raise ValueError("missing or duplicate probes")
        self._weights = (1/len(collision.hypotheses),)*len(collision.hypotheses)
        self._history = []
        self._groups = set(collision.sources)
        self._answers = {}
        self._components = [set(collision.sources)]
        self._linked = False

    @property
    def posterior(self):
        return self._weights

    @property
    def history(self):
        return tuple(self._history)

    def information(self, probe):
        p = sum(w*q for w, q in zip(self._weights, probe.yes))
        conditional = sum(w*_entropy(q) for w, q in zip(self._weights, probe.yes))
        return max(0., _entropy(p)-conditional)

    def choose(self):
        """Mutual information per unit cost. No answer is committed by asking."""
        pending = [p for p in self.probes if p.name not in self._answers]
        if not pending or self.conflict or self._linked:
            return None
        best = max(pending, key=lambda p: self.information(p)/p.cost)
        return best if self.information(best) > 1e-12 else None

    def observe(self, evidence):
        probe = next((p for p in self.probes if p.name == evidence.probe), None)
        if probe is None or evidence.collision != self.key:
            raise ValueError("unknown probe or stale collision")
        groups = set(evidence.groups)
        # Late lineage disclosures can connect two previously independent votes.
        # Suspend the diagnosis in that case, preserving the original journal.
        linked = [c for c in self._components if c & groups]
        if len(linked) > 1:
            self._linked = True
        if linked:
            for c in linked:
                self._components.remove(c)
            self._components.append(groups.union(*linked))
        else:
            self._components.append(groups)
        if groups & self._groups or evidence.answer is None:
            reason = "dependent" if groups & self._groups else "abstained"
            self._history.append((evidence, reason))
            self._groups.update(groups)
            return
        self._groups.update(groups)
        answers = self._answers.setdefault(probe.name, set())
        if answers:
            answers.add(evidence.answer)
            self._history.append((evidence, "conflict" if len(answers) > 1 else "repeat"))
            return
        answers.add(evidence.answer)
        likelihood = probe.yes if evidence.answer else tuple(1-p for p in probe.yes)
        weights = tuple(w*q for w, q in zip(self._weights, likelihood))
        total = sum(weights)
        self._weights = tuple(w/total for w in weights)
        self._history.append((evidence, "used"))

    @property
    def conflict(self):
        return any(len(answers) > 1 for answers in self._answers.values())

    @property
    def dependent_evidence(self):
        return self._linked

    @property
    def hypothesis(self):
        if self.conflict or self._linked or max(self.posterior) < .90:
            return None
        i = self.posterior.index(max(self.posterior))
        votes = 0
        for probe in self.probes:
            if probe.name in self._answers:
                yes = True in self._answers[probe.name]
                p = probe.yes if yes else tuple(1-x for x in probe.yes)
                votes += int(p[i] > sum(p)/len(p))
        return self.collision.hypotheses[i] if votes >= 2 else None

    def propose(self, *, factor=None, bounds=None):
        """An explicit candidate law only. A diagnosis alone cannot change a reader."""
        old = self.collision.law
        op, domain = old.operator, old.domain
        if self.hypothesis == "latent_variable" and factor and bounds is None:
            if factor in op.inputs:
                raise ValueError("expected a new input")
            base = op.base if isinstance(op, Expansion) else op
            product = replace(base, terms=base.terms+((factor, "1", 1),))
            op = replace(op, base=product) if isinstance(op, Expansion) else product
        elif self.hypothesis == "outside" and bounds and factor is None:
            role, lo, hi = bounds
            previous = {k: (a, b) for k, a, b in domain}
            if role in previous:
                a, b = previous[role]
                if lo < a or hi > b or (lo, hi) == (a, b):
                    raise ValueError("expected narrower bounds")
            domain = tuple(t for t in domain if t[0] != role)+(bounds,)
        else:
            raise ValueError("no supported structural change")
        stamp = digest([self.key, [asdict(p) for p in self.probes],
                        [(asdict(e), state) for e, state in self.history], factor, bounds])
        return replace(old, operator=op, domain=domain, sources=tuple(sorted(self._groups)),
                       parent=old.key, version="candidate-"+stamp)

    def validate(self, original, cases, *, factor=None, bounds=None):
        """Require reconciliation and independent, disjoint checks of the frozen change."""
        old = self.collision.law
        proposal = self.propose(factor=factor, bounds=bounds)
        journal, seen = [], set(proposal.sources)
        limits = bounds is not None
        fixes, retained = 0, 0
        subjects = set()
        for index, (layer, scope, subject, corr) in enumerate((original, *cases)):
            if (scope, subject) in subjects:
                raise ValueError("repeated subject")
            subjects.add((scope, subject))
            pair = MeasurementMap(layer.world, layer.readings.values(), (old, proposal))
            a, b = (pair.evaluate(l, scope, subject, corr) for l in (old, proposal))
            if index == 0 and a.key != self.key:
                raise ValueError("wrong starting observation")
            groups = {pair.world.records[k].source for k in a.evidence+b.evidence}
            groups.update(g for m in a.readings+b.readings for g in m.lineage)
            if index and groups & seen:
                raise ValueError("reused evidence group")
            seen.update(groups)
            journal.append((a.key, b.key, a.status, b.status))
            if a.status == "collision" and b.status == ("outside" if limits else "compatible"):
                fixes += int(index > 0)
            elif index and a.status == b.status == "compatible":
                retained += 1
            else:
                return Validation("unresolved", proposal, None, tuple(journal))
        ok = (fixes >= 1 and retained >= 1) if limits else fixes >= 2
        if not ok:
            return Validation("insufficient", proposal, None, tuple(journal))
        revised = replace(proposal, sources=tuple(sorted(seen)),
                          version="conditional-"+digest([proposal.key, journal]))
        return Validation("conditional", proposal, revised, tuple(journal))


@dataclass(frozen=True)
class Validation:
    state: str
    candidate: NumericalLaw
    revision: NumericalLaw | None
    audit: tuple
