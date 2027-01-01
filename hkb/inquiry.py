"""Finite diagnosis experiments with an explicit observation model and a stop action."""
from dataclasses import dataclass
from functools import lru_cache
import math
from .review import Diagnosis


@dataclass(frozen=True)
class Probe:
    key: str
    question: str
    family: str
    cost: int
    # Probability of the answer "yes" under each candidate diagnosis, in order.
    likelihood: tuple[float, ...]

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.key,self.question,self.family)):
            raise ValueError("unidentified question or source")
        if type(self.cost) is not int or self.cost < 1:
            raise ValueError("positive integral cost required")
        if type(self.likelihood) is not tuple or not all(0 <= v <= 1 for v in self.likelihood):
            raise ValueError("invalid measurement model")


@dataclass(frozen=True)
class Decision:
    question: Probe | None
    posterior: tuple[float, ...]
    hypothesis: tuple[str, ...] | None
    loss: float
    remaining: int


def entropy(probabilities):
    return -sum(p*math.log2(p) for p in probabilities if p>0)


class Inquiry:
    """Exact finite-horizon Bayes risk under independent families of binary tests.

    Each family can be queried once. Priors and likelihoods are caller assumptions.
    A diagnosis proposal is never written to the evidence layer.
    """
    def __init__(self, diagnosis: Diagnosis, probes, budget, *, prior=None, defer=.2):
        options = diagnosis.alternatives
        if diagnosis.truncated or not options or len(set(options)) != len(options):
            raise ValueError("complete nonempty alternatives required")
        if not 0 < defer < 1 or type(budget) is not int or not 0 <= budget <= 6:
            raise ValueError("invalid stop loss or horizon")
        self.probes = tuple(sorted(probes,key=lambda p:p.key))
        if (len({q.key for q in self.probes})!=len(self.probes) or len(self.probes)>10
                or any(len(q.likelihood)!=len(options) for q in self.probes)):
            raise ValueError("duplicate, oversized or unaligned measurements")
        self.options, self.budget, self.defer = options, budget, defer
        weights = tuple(prior) if prior is not None else (1.,)*len(options)
        if (len(weights)!=len(options) or any(v<=0 or not math.isfinite(v) for v in weights)
                or not math.isfinite(sum(weights))):
            raise ValueError("invalid prior")
        self.prior = tuple(v/sum(weights) for v in weights)
        self._solve = lru_cache(maxsize=40000)(self._plan)

    def state(self, history=()):
        """Replay a sequence of answers, rejecting unaffordable or correlated repeats."""
        by_key = {q.key:q for q in self.probes}
        remaining, used, belief = self.budget, set(), self.prior
        for key,answer in history:
            q = by_key[key]
            if type(answer) is not bool or q.family in used or q.cost>remaining:
                raise ValueError("invalid, dependent or unaffordable observation")
            used.add(q.family)
            remaining -= q.cost
            joint = [p*(v if answer else 1-v) for p,v in zip(belief,q.likelihood)]
            evidence = sum(joint)
            if not evidence:
                raise ValueError("observation incompatible with all hypotheses")
            belief = tuple(x/evidence for x in joint)
        eligible = tuple(q for q in self.probes if q.family not in used and q.cost<=remaining)
        return belief,remaining,eligible

    @staticmethod
    def _branches(belief,q):
        for answer in (True,False):
            joint = [p*(v if answer else 1-v) for p,v in zip(belief,q.likelihood)]
            mass = sum(joint)
            if mass:
                yield answer,mass,tuple(x/mass for x in joint)

    def _plan(self, history, strategy):
        belief,remaining,eligible = self.state(history)
        error = 1-max(belief)
        choose = self.options[belief.index(max(belief))] if error < self.defer-1e-12 else None
        best = Decision(None,belief,choose,min(error,self.defer),remaining)
        if strategy=="stop" or not eligible or error<=1e-12:
            return best
        if strategy=="greedy":
            def gain(q):
                h = sum(p*entropy(next_belief) for _,p,next_belief in self._branches(belief,q))
                return (entropy(belief)-h)/q.cost
            question = max(eligible,key=gain)
            if gain(question)<=1e-12:
                return best
            eligible = (question,)
        for q in eligible:
            loss = sum(p*self._solve(tuple(sorted(history+((q.key,yes),))),strategy).loss
                       for yes,p,_ in self._branches(belief,q))
            if strategy=="greedy" or loss<best.loss-1e-12 or (
                    best.question and abs(loss-best.loss)<=1e-12 and q.cost<best.question.cost):
                best = Decision(q,belief,None,loss,remaining)
        return best

    def next(self, history=(), strategy="optimal"):
        if strategy not in ("optimal","greedy","stop"):
            raise ValueError(strategy)
        return self._solve(tuple(sorted(history)),strategy)


@dataclass(frozen=True)
class GuardedDecision:
    question: Probe | None
    posteriors: tuple[tuple[float, ...], ...]
    hypothesis: tuple[str, ...] | None
    loss_bound: float
    remaining: int


class GuardedInquiry:
    """Conservative recursion over specified reliability scenarios.

    The worst scenario can change at each history. Thus the bound also applies
    to each fixed scenario, at the price of potentially unnecessary deferrals.
    """
    def __init__(self, models):
        self.models = tuple(models)
        if not self.models:
            raise ValueError("specify at least one observation model")
        def schema(m):
            return (m.options, m.prior, m.budget, m.defer,
                    tuple((q.key,q.family,q.cost,q.question) for q in m.probes))
        if any(schema(m)!=schema(self.models[0]) for m in self.models):
            raise ValueError("the experiments must agree except for likelihoods")
        if any(not 0<x<1 for m in self.models for q in m.probes for x in q.likelihood):
            raise ValueError("guarded recursion requires positive support for both answers")
        self.base = self.models[0]
        self._plan_cached = lru_cache(maxsize=40000)(self._plan)

    def _plan(self, history):
        states = [m.state(history) for m in self.models]
        beliefs = tuple(b for b,_,_ in states)
        remaining = states[0][1]
        lower = tuple(min(v) for v in zip(*beliefs))
        error = 1-max(lower)
        winner = (self.base.options[lower.index(max(lower))]
                  if error < self.base.defer-1e-12 else None)
        best = GuardedDecision(None,beliefs,winner,min(error,self.base.defer),remaining)
        for group in zip(*(s[2] for s in states)):
            q = group[0]
            yes,no = (self._plan_cached(tuple(sorted(history+((q.key,v),)))).loss_bound
                      for v in (True,False))
            risk = max(p*yes+(1-p)*no for p in
                       (sum(x*y for x,y in zip(b,probe.likelihood))
                        for b,probe in zip(beliefs,group)))
            if risk < best.loss_bound-1e-12:
                best = GuardedDecision(q,beliefs,None,risk,remaining)
        return best

    def next(self, history=()):
        return self._plan_cached(tuple(sorted(history)))
