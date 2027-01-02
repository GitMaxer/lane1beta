"""Equal-cost checks of a full or previously restricted U13 correction."""
from dataclasses import dataclass, replace
import numpy as np
from .core import digest
from .offspring import Adjudication, Evidence, Family, ProbeCheck, score
from .panels import Origin
from .validity import Sample, matrix
from .witness import Source

POLICIES = ("random", "targeted", "mixed", "sequential")


@dataclass(frozen=True)
class Restricted(Family):
    """Remove a high-amplitude strip, preserving conflicts and all other owners."""
    original: Family
    ceilings: tuple

    def __post_init__(self):
        object.__setattr__(self, "key", digest(["restricted.14", self.original.key, self.ceilings]))

    def route(self, x):
        owner, delta = self.original.route(x)
        for group, bound in enumerate(self.ceilings):
            mask = (owner == group) & (abs(delta) > bound)
            owner[mask] = -1
            delta[mask] = 0.
        return owner, delta


@dataclass(frozen=True)
class Review:
    full: Adjudication
    local: Adjudication

    @classmethod
    def audit(cls, family, a, b):
        opening = np.asarray(family.archive.opening.sample.inputs)
        ceilings = tuple(float(np.quantile(abs(m.predict(opening[list(g)])), .8)) if m else 0.
                         for m, g in zip(family.models, family.groups))
        region = Restricted(family.archive, family.mode, family.groups, family.models,
                            family.scale, family.radius, family, ceilings)
        full = family.audit(a, b)
        # Reuse the exact same independent witnesses and all template dependencies.
        checks = tuple(zip(region.evaluate(a), region.evaluate(b)))
        local = Adjudication(region, full.origin, full.witnesses, checks)
        return cls(full, local)


@dataclass(frozen=True)
class Screening:
    decision: Adjudication
    status: str
    alternatives: tuple
    policy: str
    index: tuple
    measured: tuple
    predicted: tuple
    inside: tuple
    focus: int | None
    original: Review
    baseline: tuple

    @property
    def key(self):
        d = self.decision
        return digest([d.family.key, d.witnesses, self.policy, self.index, self.measured,
                       self.predicted, self.status, self.alternatives, self.focus, self.inside])

    def restrict(self):
        """Reuse only existing measurements. Do not query another transfer source."""
        if self.status != "rejected" or self.focus is None:
            return self
        local = self.original.local
        j = self.focus
        if not any(c.group == j for c in local.children):
            return self
        keep = np.asarray(self.inside)
        old = self.decision.probes[0]
        if sum(keep) < 2 or keep.all():
            return self
        t = local.family.archive.parent.chart.tolerance
        err = abs(np.subtract(self.predicted, self.measured))
        if not np.all(err[keep] <= t) or not np.any(err[~keep] > t):
            return self
        # The screening pass stores the pre-response parent residuals per probe.
        baseline = np.asarray(self.baseline)
        if sum((abs(np.subtract(self.measured, baseline)) > t) & keep) < 2:
            return self
        receipt = replace(old, accepted=True)
        allowed = replace(local, origin=self.decision.origin, witnesses=self.decision.witnesses,
                          probes=(receipt,))
        return replace(self, decision=allowed, status="restricted")


def _questions(values, eligible, baseline, read, policy, seed, tolerance):
    """Yield exactly four distinct readings. Only the sequential plan sees a prefix."""
    rng = np.random.default_rng(seed)
    peak = eligible[np.argsort(-abs(values[eligible]), kind="stable")]
    typical = peak[np.argsort(abs(abs(values[peak])-np.median(abs(values[peak]))), kind="stable")]
    random = rng.permutation(peak) if policy == "random" else None
    indices, answers, passed = [], [], []
    for k in range(4):
        if policy == "random":
            order = random
        elif policy == "mixed":
            order = typical if k % 2 else peak
        elif policy == "sequential":
            local_error = k >= 2 and not passed[0] and passed[1]
            order = typical if k == 1 or local_error else peak
        else:
            order = peak
        i = next(int(i) for i in order if i not in indices)
        y = float(read(i))
        if not np.isfinite(y):
            raise ValueError("nonfinite probe")
        indices.append(i)
        answers.append(y)
        passed.append(abs(y-baseline[i]-values[i]) <= tolerance)
    return tuple(indices), tuple(answers)


def screen(review, menu, source, read, *, policy="sequential", seed=0, local=True):
    """Four measurements per world, including a parent control if no child qualifies."""
    if policy not in POLICIES or not isinstance(source, Source) or review.full.probes:
        raise ValueError("invalid policy or unbound transfer")
    full = review.full
    f = full.family
    chart = f.archive.parent.chart
    x = matrix(menu, 2)
    keys = frozenset(digest([chart.mode, chart.units, [v+0. for v in row]]) for row in x.tolist())
    if len(keys) != len(x) or len(keys) < 4:
        raise ValueError("need four distinct questions and a unique menu")
    design = Origin(source.groups, keys, frozenset())
    full.origin.separate(design)
    owner, delta = f.route(x)
    baseline = f.archive.parent.model.predict(x)
    j = max((c.group for c in full.children), key=lambda k: len(f.groups[k]), default=None)
    indices = np.flatnonzero(owner == j) if j is not None else np.array([], int)
    if len(indices) < 4:
        j = None
        delta = np.zeros(len(x))
        indices = np.arange(len(x))
    ix, answers = _questions(delta, indices, baseline, read, policy, seed, chart.tolerance)
    rows = list(ix)
    evidence = Evidence(Sample.read(source, x[rows], answers, chart.units, chart.mode))
    origin = f.archive.check(evidence, full.origin).merge(design)
    witnesses = full.witnesses+(digest([policy, x.tolist(), ix, evidence.key]),)
    predicted = baseline[rows]+delta[rows]
    before, after = answers-baseline[rows], answers-predicted
    t = chart.tolerance
    check = score(before, after, t)
    accepted = bool(j is not None and check.fixed >= 3 and check.rms_after <= t)
    in_region = review.local.family.route(x[rows])[0] == j if j is not None else np.zeros(4, bool)
    if j is None:
        status = "insufficient" if not any(f.models) or full.children else "audit_refusal"
        alternatives = ("unmodeled_effect", "insufficient_support", "noise")
    elif accepted:
        status = "full"
        alternatives = ("stable_response", "unobserved_change")
    else:
        status = "rejected"
        flipped = (abs(before+delta[rows]) <= t) & (abs(before) > t)
        if sum(flipped) >= 3:
            alternatives = ("condition_change", "common_sign_error")
        elif sum(in_region & (abs(after) <= t)) >= 2 and np.any(~in_region & (abs(after) > t)):
            alternatives = ("formula_limit", "local_change")
        else:
            alternatives = ("formula_limit", "condition_change", "new_effect")
    forecast = tuple(predicted.tolist())
    receipt = ProbeCheck(-1 if j is None else j, ix, forecast, answers, accepted)
    decision = replace(full, origin=origin, witnesses=witnesses, probes=(receipt,))
    result = Screening(decision, status, alternatives, policy, ix, answers, forecast,
                       tuple(in_region.tolist()), j, review, tuple(baseline[rows].tolist()))
    return result.restrict() if local else result
