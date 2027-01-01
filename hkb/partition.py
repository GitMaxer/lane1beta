"""Joint admission on remaining coverage, including revalidation after suspension."""
from dataclasses import dataclass
import numpy as np
from .bridges import Balance, Origin, balance
from .core import digest
from .topology import Assessment, Edition, LawBook, resolve


@dataclass(frozen=True)
class Review(Assessment):
    training: Balance | None


def contrast(rules, i, enabled, base, masks):
    """Marginal change owned by this rule after its refinements take their slices."""
    prefix = [j for j in enabled if j < i]
    before, _ = resolve(base, rules, prefix, masks)
    after, _ = resolve(base, rules, prefix+[i], masks)
    for j in enabled:
        if set(rules[i].term) < set(rules[j].term):
            after[masks[j]] = before[masks[j]]
    return before, after


def decide(rules, evaluate, previous=None, revoked=None, *, extra=None):
    """Shared 04/05 gate. Recompute the remaining domain after every removal."""
    enabled = list(previous.active if previous else range(len(rules)))
    log = {d.rule: d for d in previous.decision} if previous else {}

    def remove(i, report):
        enabled.remove(i)
        log[i] = report
        for j in enabled.copy():
            if not set(rules[j].parents).issubset(enabled):
                enabled.remove(j)
                log[j] = Review(j, "blocked", None, None, None)

    if revoked is not None:
        remove(revoked, Review(revoked, "suspended", None, None, None))
    # Remove one failed refinement and recompute. A node is never reintroduced.
    # At most len(rules) removals are possible.
    while True:
        for i in reversed(enabled):
            fit, witness, local = evaluate(i, tuple(enabled))
            state = ("training_failed" if not fit.passed else
                     "witness_failed" if not witness.passed else
                     "local_failed" if not local.passed else "active")
            if state == "active" and extra is not None and not extra(i, witness, local):
                state = "uncertain"
            report = Review(i, state, witness, local, fit)
            if state != "active":
                remove(i, report)
                break
            log[i] = report
        else:
            break
    decisions = tuple(log[i] for i in range(len(rules)))
    return decisions


class PartitionBook(LawBook):
    """Search provisionally. Demand the same final threshold on all three panels."""
    def __init__(self, world, training, core, *, depth=3, width=5, provisional=True):
        if type(provisional) is not bool:
            raise ValueError("invalid mode")
        self._provisional = provisional
        super().__init__(world, training, core, depth=depth, width=width)
        self.key = digest([self.key, "partition-04", provisional])
        self._training = (*self._prepare(training), np.array(training.labels))
        self._checks = {}

    def _effect(self, i, enabled, inputs):
        for base, masks, labels in inputs:
            yield balance(*contrast(self.rules, i, enabled, base, masks), labels)

    def _review(self, origins, inputs, previous=None, revoked=None, reason=""):
        decisions = decide(self.rules, lambda i, active: self._effect(i, active, inputs),
                           previous, revoked)
        version = Edition(self.key, *origins, decisions, previous.key if previous else "", reason)
        self._checks[version] = inputs
        return self._issue(version)

    def validate(self, world, witness, destination):
        origins, inputs = [], [self._training]
        for panel in (witness, destination):
            self._check(world, panel)
            origin = Origin.observed(world, panel)
            if not all(origin.independent(prev) for prev in [self.origin, *origins]):
                raise ValueError("reused source or subject")
            origins.append(origin)
            inputs.append((*self._prepare(panel), np.array(panel.labels)))
        return self._review(origins, inputs)

    def suspend(self, edition, rule, reason):
        self._verify(edition)
        if type(rule) is not int or rule not in edition.active or not reason.strip():
            raise ValueError("expected an active node and a reason")
        return self._review((edition.witness, edition.destination), self._checks[edition],
                            edition, rule, reason)
