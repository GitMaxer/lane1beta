"""Recheck a disputed explanation with paired reference and current regimes."""
from dataclasses import dataclass
import numpy as np
from .core import digest
from .evolution import evolve_family
from .offspring import Adjudication, Archive, discover_children
from .panels import Origin
from .sampling import Screening
from .temporal import rms
from .witness import Unresolved


@dataclass(frozen=True)
class Diagnosis:
    prior: Screening
    refinement: Adjudication
    current: Adjudication
    origin: Origin
    status: str
    alternatives: tuple
    checks: tuple
    emerging: tuple
    selected: str

    @property
    def key(self):
        return digest([self.prior.key, self.refinement.family.key, self.current.family.key,
                       sorted(self.origin.facts), self.status, self.alternatives,
                       self.checks, self.emerging, self.selected])

    def predict(self, x, *, units, mode, withdrawn=(), probe=False):
        if self.origin.groups.intersection(withdrawn):
            raise Unresolved("withdrawn_diagnosis")
        if self.selected == "abstain":
            raise Unresolved("unresolved_regime")
        d = {"prior": self.prior.original.full, "refined": self.refinement,
             "current": self.current}[self.selected]
        return d.predict(x, units=units, mode=mode, withdrawn=withdrawn, probe=probe)

    def evaluate(self, test):
        archive = self.prior.decision.family.archive
        archive.check(test, self.origin)
        s = test.sample
        if self.selected == "abstain":
            return archive.parent.model.predict(s.inputs)
        return self.predict(s.inputs, units=s.units, mode=s.mode, probe=True)[0]


def _predict(d, block):
    s = block.sample
    return d.predict(s.inputs, units=s.units, mode=s.mode, probe=True)


def _check(prior, revised, block):
    """Compare alternatives on exactly the old child's domain."""
    y = np.asarray(block.sample.outputs)
    baseline = prior.family.archive.parent.model.predict(block.sample.inputs)
    p, owner = _predict(prior, block)
    r, _ = _predict(revised, block)
    mask = owner >= 0
    if sum(mask) < 8:
        return None
    return tuple(rms((y-v)[mask]) for v in (p, r, 2*baseline-p))


def _novel(child, current, prior, reference):
    """A new domain must have been observed and quiet in BOTH reference panels."""
    parent = prior.family.archive.parent
    for block in reference:
        _, now = _predict(current, block)
        _, old = _predict(prior, block)
        mask = now == child.group
        if sum(mask) < 8 or np.any(old[mask] >= 0):
            return False
        err = block.sample.outputs-parent.model.predict(block.sample.inputs)
        if rms(err[mask]) > parent.chart.tolerance:
            return False
    return True


def recheck(screening, refinement, reference, opening, audits):
    """All new panels are disjoint. The reference setting is actively restored."""
    prior = screening.original.full
    archive = prior.family.archive
    if (len(reference) != 2 or len(audits) != 2 or refinement.probes
            or prior.family.archive.key != refinement.family.archive.key
            or prior.witnesses != refinement.witnesses or prior.origin != refinement.origin):
        raise ValueError("need matching initial evidence and two repetitions per regime")
    seen = screening.decision.origin
    for block in (*reference, opening, *audits):
        seen = archive.check(block, seen)
    # Even the new explanation must earn its own conditional status.
    candidates = discover_children(Archive(archive.parent, opening), mode="flexible")
    current = evolve_family(candidates).audit(*audits)
    emerging = tuple(c.group for c in current.children if _novel(c, current, prior, reference))
    checks = tuple(_check(prior, refinement, b) for b in (*reference, *audits))
    status = "insufficient"
    alternatives = ("formula_limit", "condition_change", "new_effect", "noise")
    selected = "abstain"
    if all(c is not None for c in checks):
        t = archive.parent.chart.tolerance
        stable = all(c[0] <= t for c in checks)
        changed = all(c[0] <= t for c in checks[:2]) and all(
            c[0] > t and c[2] <= t for c in checks[2:])
        improved = all(c[1] <= min(t, .5*c[0]) for c in checks)
        if stable and emerging:
            status, alternatives = "additional_response", ("new_effect", "common_error")
            selected = "current"
        elif changed:
            status, alternatives = "regime_change", ("condition_change", "common_sign_error")
            if current.children:
                selected = "current"
        elif improved:
            status, alternatives = "formula_limit", ("better_approximation", "shared_bias")
            selected = "refined"
        elif stable:
            status, alternatives = "stable_on_support", ("unchanged", "undetected_effect")
            selected = "prior"
        else:
            status = "ambiguous"
    return Diagnosis(screening, refinement, current, seen, status, alternatives, checks,
                     emerging, selected)
