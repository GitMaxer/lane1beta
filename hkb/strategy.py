"""Learn candidate and question choices from disjoint completed experiments."""
from collections import Counter
from dataclasses import dataclass, field, replace
import numpy as np
from .compound import Program, RECIPES, synthesize
from .core import digest
from .evolution import _context, evolve_family
from .offspring import discover_children
from .panels import Origin
from .preservation import assess, revise
from .sampling import POLICIES, Review, screen
from .witness import Unresolved

CLASSES = ("simple", "ordinary", "compound")
ACTIONS = tuple((name, policy) for name in CLASSES for policy in POLICIES)


@dataclass(frozen=True)
class Options:
    families: tuple
    selection: object
    scores: tuple
    features: tuple
    memory: object = None

    @property
    def key(self):
        return digest([[f.key for f in self.families], self.selection.key, self.scores,
                       self.memory.key if self.memory else None])

    @property
    def prior(self):
        return self.families[1]


def options(archive, selection, recipes=RECIPES):
    """No audit answer, menu response or outcome is available to this stage."""
    archive.check(selection, archive.origin)
    simple = discover_children(archive)
    prior = evolve_family(discover_children(archive, mode="flexible"))
    new = synthesize(prior, recipes)
    families = simple, prior, new
    scores = tuple(assess(f, selection) for f in families)
    n = max(1, len(archive.events))
    losses = np.asarray([s[0] for s in scores])/n
    spread = np.log1p(losses)
    peak = max((abs(e.delta) for e in archive.events), default=0.)
    features = (*spread.tolist(), np.log1p(n)/5, min(1., peak/.04),
                min(1., len(simple.groups)/4), *(min(1., 10*s[1]/n) for s in scores))
    return Options(families, selection, scores, tuple(float(v) for v in features))


@dataclass(frozen=True)
class Experience:
    context: tuple
    features: tuple
    losses: tuple
    supported: tuple
    witnesses: tuple
    origin: Origin

    @property
    def key(self):
        return digest([self.context, self.features, self.losses, self.supported, self.witnesses])


def train_episode(plan, audits, menu, feedback, *, seed):
    """Full-information feedback from one historical environment, never a target test."""
    base = plan.prior.archive
    origin = base.origin
    if plan.memory is not None:
        raise ValueError("use independent full-information training episodes")
    if len(audits) != 2:
        raise ValueError("two audits required")
    for block in (plan.selection, *audits, menu, feedback):
        origin = base.check(block, origin)
    t = base.parent.chart.tolerance
    losses, receipts, successes = [], [], set()
    for family in plan.families:
        review = Review.audit(family, *audits)
        for policy in POLICIES:
            offer = menu.sample
            run = screen(review, offer.inputs, offer.source, offer.outputs.__getitem__,
                         seed=seed, policy=policy)
            report = run.decision.transfer(feedback)
            s = report.performance
            failed = sum(c.state != "passed" for _, c in report.checks)
            # One expired transfer and newly broken predictions carry extra loss.
            loss = s.n*(s.rms_after/t)**2+4*s.broken+8*failed
            losses.append(float(loss))
            receipts.append(run.key)
            for child, (_, check) in zip(run.decision.children, report.checks):
                if isinstance(child.operator, Program) and check.state == "passed":
                    successes.add(child.operator.recipe)
    witnesses = (plan.key, menu.key, feedback.key, *receipts)
    return Experience(_context(plan.prior), plan.features, tuple(losses),
                      tuple(sorted(successes)), witnesses, origin)


@dataclass(frozen=True)
class ExperienceBook:
    episodes: tuple = ()
    origin: Origin = field(init=False)
    key: str = field(init=False)
    recipes: tuple = field(init=False)

    def __post_init__(self):
        if type(self.episodes) is not tuple:
            raise ValueError("immutable history required")
        seen = Origin(frozenset(), frozenset(), frozenset())
        counts = Counter()
        for e in self.episodes:
            if (e.context != self.episodes[0].context or len(e.losses) != len(ACTIONS)
                    or not np.isfinite(e.losses).all()):
                raise ValueError("inconsistent experiment context or losses")
            seen = seen.separate(e.origin)
            counts.update(set(e.supported))  # never count policies as replications
        object.__setattr__(self, "origin", seen)
        object.__setattr__(self, "key", digest(["experience.15", [e.key for e in self.episodes]]))
        object.__setattr__(self, "recipes", tuple(r for r in RECIPES if counts[r] >= 2))

    def append(self, episode):
        return ExperienceBook(self.episodes+(episode,))

    def without(self, group):
        if group not in self.origin.groups:
            raise ValueError("unknown historical source")
        return ExperienceBook(tuple(e for e in self.episodes if group not in e.origin.groups))

    def plan(self, archive, selection):
        if not self.episodes:
            raise Unresolved("empty_history")
        self.origin.separate(archive.check(selection, archive.origin))
        plan = options(archive, selection, self.recipes)
        if _context(plan.prior) != self.episodes[0].context:
            raise ValueError("different experiment context")
        return replace(plan, memory=self)

    def recommend(self, plan):
        if not self.episodes:
            raise Unresolved("empty_history")
        if _context(plan.prior) != self.episodes[0].context:
            raise ValueError("incompatible histories")
        self.origin.separate(plan.prior.archive.check(plan.selection, plan.prior.archive.origin))
        z = np.asarray([e.features for e in self.episodes])
        distances = np.linalg.norm(z-plan.features, axis=1)
        near = np.argsort(distances, kind="stable")[:5]
        losses = np.asarray([e.losses for e in self.episodes])[near]
        regret = losses-losses.min(axis=1, keepdims=True)
        regret /= np.maximum(1., regret.max(axis=1, keepdims=True))
        history = np.average(regret, axis=0, weights=1/(.02+distances[near]))
        # Keep a local selection penalty even when history is unanimous.
        cost = np.asarray([s[0] for s in plan.scores])
        current = (cost-cost.min())/max(1., float(np.ptp(cost)))
        total = history+.4*np.repeat(current, len(POLICIES))
        index = int(np.argmin(total))
        return ACTIONS[index], tuple(self.episodes[i].key for i in near), tuple(total.tolist())


@dataclass(frozen=True)
class Strategy:
    family: object
    action: tuple
    neighbors: tuple
    costs: tuple
    attempts: int

    def run(self, audits, menu, source, read, *, seed):
        if len(audits) != 2:
            raise ValueError("two audits required")
        review = Review.audit(self.family, *audits)
        return screen(review, menu, source, read, policy=self.action[1], seed=seed)


def select_strategy(plan, *, history=None, protect=True, fixed=None):
    """Choose and freeze one family and a probe rule before reading either audit."""
    if plan.memory and history and plan.memory.key != history.key:
        raise ValueError("mismatched operator and strategy histories")
    neighbors, costs = (), ()
    if fixed is not None:
        if fixed not in ACTIONS or history is not None:
            raise ValueError("unknown or conflicting strategy")
        action = fixed
    elif history is None:
        index = min(range(len(plan.scores)), key=lambda j: plan.scores[j][0])
        action = CLASSES[index], "sequential"
    else:
        action, neighbors, costs = history.recommend(plan)
    f = plan.families[CLASSES.index(action[0])]
    revision = revise(plan.prior, f, plan.selection, protect=protect,
                      reasons=(plan.key, action, neighbors, protect), history=history or plan.memory)
    attempts = (getattr(f, "attempts", 0) if fixed else plan.families[-1].attempts)
    return Strategy(revision, action, neighbors, costs, attempts)
