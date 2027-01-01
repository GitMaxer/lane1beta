"""One conditional extension of a frozen class model, with source and destination gates."""
from dataclasses import dataclass, replace
from itertools import combinations
import numpy as np
from .core import digest
from .semantic import SemanticModel, _readonly
from .multiscale import ExceptionBank, _fixed


def restrict(panel, width):
    """Prefix view used by the unextended reader. Remove unrelated evidence via View.extract
    when returning standalone proposals. Here the full panel supplies the audit trail."""
    view = replace(panel.view, inputs=panel.view.inputs[:width])
    return replace(panel, view=view, records=tuple(r[:width] for r in panel.records))


@dataclass(frozen=True)
class Balance:
    changed: int
    fixed: int
    spoiled: int

    @property
    def passed(self):
        return (self.changed >= 8 and 100*self.fixed >= 65*self.changed
                and self.fixed > self.spoiled)


def balance(base, new, y):
    changed = base != new
    return Balance(int(changed.sum()), int((changed & (new == y)).sum()),
                   int((changed & (base == y)).sum()))


@dataclass(frozen=True)
class Origin:
    scope: str
    groups: frozenset
    subjects: frozenset

    @classmethod
    def observed(cls, world, panel):
        _fixed(panel)
        if panel != panel.view.extract(world, panel.queries, training=True):
            raise ValueError("unverified observations")
        refs = {k for row in panel.evidence for k in row}
        for q in panel.queries:
            refs.update(f.key for f in world.lookup(q.scope, q.subject, panel.view.relation))
        scopes = {q.scope for q in panel.queries}
        if len(scopes) != 1:
            raise ValueError("expected one domain")
        return cls(scopes.pop(), frozenset(world.records[k].source for k in refs),
                   frozenset(q.subject for q in panel.queries))

    def independent(self, other):
        return self.groups.isdisjoint(other.groups) and self.subjects.isdisjoint(other.subjects)


def _search(rows, core, base, y, classes):
    # Enumerate observed conjunctions only, counting each subject once.
    candidates = {}
    for i, row in enumerate(rows):
        literals = [(j, v) for j, v in enumerate(row) if v is not None]
        for size in (1, 2, 3):
            for term in combinations(literals, size):
                if term[-1][0] >= core:
                    candidates.setdefault(term, []).append(i)
    best = None
    tested = 0
    for term, indices in candidates.items():
        if len(indices) < 8:
            continue
        for label in range(classes):
            tested += 1
            prev = base[indices]
            stat = balance(prev, np.full(len(indices), label), y[indices])
            if not stat.passed:
                continue
            key = (stat.spoiled-stat.fixed, len(term), term, label)
            if best is None or key < best[0]:
                best = (key, stat)
    return best, len(candidates), tested


def _indicator(rows, term):
    return np.array([all(row[j] == value for j, value in term) for row in rows], dtype=float)


@dataclass(frozen=True)
class Axis:
    term: tuple
    label: int
    weights: np.ndarray
    rms: float
    rank: int
    orthogonality: float
    balance: Balance

    def residual(self, records, design):
        return (_indicator(records, self.term) - design @ self.weights) / self.rms


@dataclass(frozen=True)
class Gate:
    model: str
    witness: Origin
    destination: Origin
    replication: Balance
    local: Balance

    @property
    def passed(self):
        return self.replication.passed and self.local.passed


class _GuardedReader:
    """Shared baseline, provenance, admission and decision trace."""
    def __init__(self, world, training, core):
        if type(core) is not int or not 1 <= core < len(training.view.inputs):
            raise ValueError("specify initial paths and additional context")
        self.origin = Origin.observed(world, training)
        self.core, self.view = core, training.view
        self.base = SemanticModel(restrict(training, core))
        design = self._design(training)
        old = self._old(design)
        self.exceptions = ExceptionBank.capture(
            world, training, predictions=tuple(self.view.classes[j] for j in old))
        self._verified = set()
        self.axis = None

    def _design(self, panel):
        rows = restrict(panel, self.core).records
        x = self.base.space.transform(rows, self.base.embedding)
        return np.column_stack((np.ones(len(rows)), x))

    def _old(self, design):
        return (self.base.my + (design[:, 1:] - self.base.mx) @ self.base.coef).argmax(1)

    def _check(self, panel):
        _fixed(panel)
        if panel.version != self.base.version or panel.view != self.view:
            raise ValueError("stale snapshot or wrong semantic paths")

    def _validate(self, panel):
        return balance(self._predict(panel, "base"), self._predict(panel, "extended"),
                       np.array(panel.labels))

    def validate(self, world, witness, destination):
        self._check(witness)
        self._check(destination)
        w, d = (Origin.observed(world, p) for p in (witness, destination))
        if not (w.independent(d) and self.origin.independent(w) and self.origin.independent(d)):
            raise ValueError("source group or subject reused")
        gate = Gate(self.key, w, d, self._validate(witness), self._validate(destination))
        self._verified.add(gate)
        return gate

    def predict(self, panel, gate):
        """Return ordered class indices. Both confirmations are required for use."""
        self._check(panel)
        self.base.check(restrict(panel, self.core))
        if (gate not in self._verified or self.key != gate.model or any(q.scope != gate.destination.scope or
                q.subject in gate.witness.subjects or q.subject in gate.destination.subjects
                for q in panel.queries)):
            raise ValueError("wrong gate, destination or overlap")
        return self._predict(panel, "extended" if gate.passed else "base")

    def explain(self, panel, gate, index):
        """One decision with the original input keys. Never construct an observed Fact."""
        final = self.predict(panel, gate)
        baseline = self._predict(panel, "base")
        candidate = self._predict(panel, "extended")
        q = panel.queries[index]
        return dict(snapshot=panel.version, model=self.key, subject=q.subject, scope=q.scope,
                    relation=self.view.relation, origin="inferred", evidence=panel.evidence[index],
                    condition=tuple((self.view.inputs[j], v) for j, v in self.axis.term)
                    if self.axis else (), base=q.candidates[baseline[index]],
                    candidate=q.candidates[candidate[index]], decision=q.candidates[final[index]],
                    replicated=gate.replication.passed, locally_supported=gate.local.passed,
                    changed=bool(baseline[index] != final[index]))

    def ablation(self, panel, gate, mode):
        """Offline evaluation only. 'extended' deliberately bypasses failed gates."""
        self.predict(panel, gate)
        if mode not in ("base", "projected", "extended"):
            raise ValueError(mode)
        return self._predict(panel, mode)


class Extension(_GuardedReader):
    """Discover once. No alternative is selected after a failed validation."""
    def __init__(self, world, training, core):
        super().__init__(world, training, core)
        design = self._design(training)
        old = self._old(design)
        best, self.terms, self.tested = _search(training.records, core, old,
                                                np.array(training.labels), len(self.view.classes))
        self.reason = "insufficient_support"
        self.key = digest([self.base.key, vars(self.view), training.records, "residual-03"])
        if best is None:
            return
        (_, _, term, label), stat = best
        values = _indicator(training.records, term)
        weights, _, rank, _ = np.linalg.lstsq(design, values, rcond=1e-10)
        diff = values - design @ weights
        rms = float(np.sqrt(np.mean(diff**2)))
        if rms < 1e-8:
            self.reason = "redundant"
            return
        error = float(abs(design.T @ (diff/rms)).max()/len(diff))
        if error > 1e-7:
            raise ArithmeticError("unstable residual")
        self.axis = Axis(term, label, _readonly(weights), rms, int(rank), error, stat)
        self.reason = "candidate"

    def _predict(self, panel, mode):
        design = self._design(panel)
        base = self._old(design)
        axis = self.axis
        if mode == "base" or axis is None:
            return base
        signal = design @ axis.weights
        if mode == "extended":
            signal += axis.rms * axis.residual(panel.records, design)
        elif mode != "projected":
            raise ValueError(mode)
        return np.where(signal > .5, axis.label, base)


class ContextReader(_GuardedReader):
    """The same admission protocol for a frozen full-feature 02 model."""
    def __init__(self, world, training, core, *, method):
        if method not in ("linear", "uniform", "adaptive"):
            raise ValueError("choose a frozen feature model")
        super().__init__(world, training, core)
        self.full = SemanticModel(training, method)
        self.key = digest([self.base.key, self.full.key, "context-03"])

    def _predict(self, panel, mode):
        if mode == "base":
            return self._old(self._design(panel))
        if mode != "extended":
            raise ValueError("no residual coordinate for this model")
        # Validation outcomes are compared only after both predictions.
        return self.full.scores(replace(panel, labels=())).argmax(1)


class Audit:
    """Recheck a gate on up to eight changed predictions. No use of hidden answers."""
    def __init__(self, model, panel, gate, seed):
        self.panel = panel
        self._new = model.predict(panel, gate)
        self._old = model.ablation(panel, gate, "base")
        changed = np.flatnonzero(self._new != self._old)
        self.indices = tuple(map(int, np.random.default_rng(seed).permutation(changed)[:8]))
        self._answers = {}

    def ask(self):
        if len(self._answers) < len(self.indices):
            i = self.indices[len(self._answers)]
            return self.panel.queries[i]
        return None

    def observe(self, world, question, label):
        if (world.version != self.panel.version or question is None or
                question != self.ask() or label not in question.candidates):
            raise ValueError("invalid audit response")
        i = self.indices[len(self._answers)]
        self._answers[i] = question.candidates.index(label)

    def finish(self):
        if self.ask() is not None:
            raise ValueError("pending checks")
        idx = list(self.indices)
        report = balance(self._old[idx], self._new[idx], np.array(list(self._answers.values())))
        remaining = np.ones(len(self.panel.queries), dtype=bool)
        remaining[idx] = False
        return report, remaining, (self._new if report.passed else self._old)[remaining]
