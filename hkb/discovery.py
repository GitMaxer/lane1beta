"""Small, dimensionally constrained symbolic search on signed residuals."""
from dataclasses import dataclass, replace
from itertools import combinations, product
from math import log
import numpy as np
from .core import digest
from .measurement import Expansion, NumericalLaw, Product, UNITS
from .panels import Origin, Panel, Point, compare


def directions(columns, simple=False):
    """Emit canonical dimensionless monomials. Names carry no prior."""
    for k, unit in columns:
        if not any(UNITS[unit][0]):
            for power in ((1,) if simple else (1, -1, 2, -2)):
                yield ((k, unit, power),)
    if simple:
        return
    for (a, u), (b, v) in combinations(columns, 2):
        for i, j in product((1, -1), repeat=2):
            terms = ((a, u, i), (b, v, j))
            if not any(Product(1., "1", terms).dimension):
                yield terms


def robust_fit(x, y, scale):
    """IRLS with Huber weights in normalized measurement coordinates."""
    design = x/scale[:, None]
    target = y/scale
    w = np.ones(len(y))
    for _ in range(10):
        coef, _, rank, singular = np.linalg.lstsq(design*w[:, None], target*w, rcond=1e-10)
        if rank != x.shape[1]:
            return None
        e = abs(design@coef-target)
        nxt = np.sqrt(1.5 / np.maximum(e, 1.5))
        if np.max(abs(w-nxt)) < 1e-6:
            break
        w = nxt
    return coef


def loss(error):
    return float(5*np.log1p((error/2)**2).sum())


def screen(matrix, residual, scale, count):
    """Largest absolute cosines after removing the constant mode."""
    w = scale**-2
    w /= w.sum()
    x = matrix - w@matrix
    y = residual - w@residual
    norm = np.sqrt(w@(x*x) * (w@(y*y)))
    corr = abs((w*y)@x) / np.maximum(1e-30, norm)
    return list(map(int, np.argsort(-corr, kind="stable")[:count]))


@dataclass(frozen=True)
class Fit:
    operator: Expansion
    score: float

    @property
    def support(self):
        return tuple(sorted(term.terms for term in self.operator.components))


@dataclass(frozen=True)
class Search:
    parent: NumericalLaw
    origin: Origin
    key: str
    training_key: str
    alternatives: tuple
    evaluated: int

    rivals: tuple = ()

    def plan(self, pool, count, *, seed=0):
        """Additional discovery measurements. No access to audit labels."""
        if (not pool.blind or pool.law != self.parent or type(count) is not int
                or not 1 <= count <= len(pool.points)):
            raise ValueError("need a masked pool and a feasible budget")
        self.origin.separate(pool.origin)
        if len(self.rivals) < 2:
            ix = np.random.default_rng(seed).choice(len(pool.points), count, replace=False)
        else:
            ratios = [pool.predict(replace(self.parent, operator=f.operator,
                                  parent=self.parent.key))/pool.base for f in self.rivals]
            ix = np.argsort(-np.var(ratios, axis=0), kind="stable")[:count]
        return tuple(map(int, ix))

    def choose(self, pool=None, reveal=None, *, policy="passive", seed=0, budget=3):
        """Freeze before querying. An answer can only eliminate a frozen candidate."""
        if (policy not in ("passive", "random", "active") or type(budget) is not int
                or not 0 <= budget <= 3):
            raise ValueError("invalid policy or question budget")
        origin, answers = self.origin, []
        options = self.alternatives
        if not options:
            return Choice(self.parent, self.training_key, None, origin, (), "insufficient")
        if pool is not None:
            if pool.law != self.parent or not pool.blind:
                raise ValueError("expected masked questions for the same law")
            origin = origin.separate(pool.origin)
        if len(options) > 1 and policy != "passive" and budget:
            if pool is None or reveal is None:
                raise ValueError("missing question pool or reader")
            pred = np.array([pool.predict(replace(self.parent, operator=f.operator,
                             parent=self.parent.key))/pool.base for f in options])
            cost = np.zeros(len(options))
            unused = list(range(len(pool.points)))
            rng = np.random.default_rng(seed)
            for _ in range(min(budget, len(unused))):
                gap = np.ptp(pred[:, unused], axis=0)
                if policy == "active" and gap.max() < 1e-10:
                    break
                j = unused.pop(int(gap.argmax() if policy == "active" else rng.integers(len(unused))))
                p = Point.read(self.parent, reveal(j))
                a = p.assessment
                q = pool.points[j]
                if (a.observed is None or a.subject != q.assessment.subject
                        or a.scope != q.assessment.scope or p.inputs != q.inputs
                        or a.expected != q.assessment.expected
                        or not q.origin.groups <= p.origin.groups
                        or not q.origin.facts <= p.origin.facts):
                    raise ValueError("answer does not match the chosen question")
                self.origin.separate(p.origin)
                origin = origin.merge(p.origin)
                answers.append((j, a.key))
                scale = max(1e-6, a.uncertainty/a.expected, self.parent.tolerance/a.expected)
                cost += ((pred[:, j] - a.observed/a.expected)/scale)**2
                order = np.argsort(cost)
                if cost[order[1]] - cost[order[0]] > 4:
                    options = (options[order[0]],)
                    break
        if len(options) != 1:
            return Choice(self.parent, self.training_key, None, origin, tuple(answers), "ambiguous")
        version = digest([self.key, answers, options[0].support])
        law = replace(self.parent, operator=options[0].operator, parent=self.parent.key,
                      version="candidate-"+version,
                      sources=tuple(sorted(origin.groups.union(self.parent.sources))))
        return Choice(self.parent, self.training_key, law, origin, tuple(answers), "proposed")


@dataclass(frozen=True)
class Choice:
    parent: NumericalLaw
    training_key: str
    proposal: NumericalLaw | None
    origin: Origin
    answers: tuple
    status: str

    def challenge(self, train, pool, count):
        """Rank masked candidates by extrapolation in the frozen formula basis."""
        if (not self.proposal or not pool.blind or train.blind or self.parent != train.law
                or self.parent != pool.law or not 1 <= count <= len(pool.points)
                or train.key != self.training_key):
            raise ValueError("need a frozen model, its training rows and a masked pool")
        self.origin.separate(pool.origin)
        distances = np.zeros(len(pool.points))
        for part in self.proposal.operator.components:
            def column(panel):
                return np.prod([np.asarray(panel.columns[k, u])**p for k, u, p in part.terms], axis=0)
            x = column(train)
            distances += ((column(pool)-x.mean())/max(x.std(), 1e-12))**2
        return tuple(map(int, np.argsort(-distances, kind="stable")[:count]))

    def audit(self, first, second, *, challenge=None):
        origin = self.origin
        checks = []
        panels = (first, second) if challenge is None else (first, second, challenge)
        for panel in panels:
            if panel.blind or panel.law != self.parent:
                raise ValueError("audit requires observed panels of the same law")
            origin = origin.separate(panel.origin)
            if set(self.parent.sources) & panel.origin.groups:
                raise ValueError("parent law already used these groups")
            if self.proposal:
                checks.append(compare(panel, panel.predict(self.proposal)/panel.base))
        revision = None
        if checks and all(c.passed for c in checks):
            pin = digest([self.proposal.key, *(p.key for p in panels)])
            revision = replace(self.proposal, version="conditional-"+pin,
                               sources=tuple(sorted(origin.groups.union(self.parent.sources))))
        return Decision(self, revision, tuple(checks), origin)


@dataclass(frozen=True)
class Decision:
    choice: Choice
    revision: NumericalLaw | None
    checks: tuple
    origin: Origin

    def predict(self, test):
        if not test.blind or test.law != self.choice.parent:
            raise ValueError("expected a masked target")
        self.origin.separate(test.origin)
        if set(self.choice.parent.sources) & test.origin.groups:
            raise ValueError("parent law already used these groups")
        return test.predict(self.revision or self.choice.parent)


def discover(panel: Panel, *, mode="sparse", collisions_only=False):
    if mode not in ("factor", "affine", "sparse", "hierarchy") or panel.blind:
        raise ValueError("invalid search mode or masked training observations")
    base = panel.law.operator
    if type(base) is not Product:
        raise ValueError("search requires an unexpanded product law")
    key = digest([panel.key, mode, collisions_only])
    empty = Search(panel.law, panel.origin, key, panel.key, (), 0)
    mask = np.array(panel.collisions if collisions_only else [True]*len(panel.points))
    if mask.sum() < 8 or sum(panel.collisions) < 3:
        return empty
    y = np.array(panel.ratio)[mask]
    scale = np.array(panel.scale)[mask]
    terms, columns = [], []
    for term in directions(panel.columns, mode in ("factor", "affine")):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = np.prod([np.asarray(panel.columns[k, u])[mask]**p for k, u, p in term], axis=0)
        if np.isfinite(values).all() and np.ptp(values) > 1e-12:
            terms.append(term)
            columns.append(values)
    if not terms:
        return empty
    x = np.column_stack(columns)
    fits = []
    penalty = log(len(y)) + 2*log(len(terms))

    def fit(ix):
        design = np.column_stack((np.ones(len(y)), x[:, ix]))
        beta = (np.array([0., 1.]) if mode == "factor" else robust_fit(design, y, scale))
        if beta is None:
            return None
        residual = y-design@beta
        parts = tuple(Product(float(c), "1", terms[i]) for c, i in zip(beta[1:], ix))
        op = Expansion(base, float(beta[0]), parts)
        score = loss(residual/scale) + penalty*len(ix)
        fits.append(Fit(op, score))
        return score, ix[0], residual

    singles = [r for i in range(len(terms)) if (r := fit((i,))) is not None]
    if mode in ("sparse", "hierarchy"):
        # Search pairs both by marginal alignment and after subtracting a strong axis.
        indices = screen(x, y, scale, 10)
        pairs = set(combinations(sorted(indices), 2))
        for _, i, residual in sorted(singles, key=lambda a: a[0])[:6]:
            for j in screen(x, residual, scale, 8):
                if i != j:
                    pairs.add(tuple(sorted((i, j))))
        for pair in sorted(pairs):
            fit(pair)
    if mode == "hierarchy":
        # Nested univariate families. Orders 1 and 2 already occur in the
        # ordinary search, so never count identical supports as alternatives.
        for term in tuple(terms):
            if len(term) != 1 or term[0][-1] != 1:
                continue
            k, u, _ = term[0]
            square = ((k, u, 2),)
            if square not in terms:
                continue
            ix = [terms.index(term), terms.index(square)]
            if tuple(ix) not in pairs:
                fit(tuple(ix))
            for power in range(3, 6):
                with np.errstate(over="ignore"):
                    column = x[:, ix[0]]**power
                if not np.isfinite(column).all():
                    break
                ix.append(len(terms))
                terms.append(((k, u, power),))
                x = np.column_stack((x, column))
                fit(tuple(ix))
    fits.sort(key=lambda f: f.score)
    if not fits or fits[0].score >= loss((y-1)/scale):
        return replace(empty, evaluated=len(fits))
    close = tuple(f for f in fits if f.score <= fits[0].score+2.)
    rivals = tuple(f for f in fits[:8] if f.score <= fits[0].score+2*penalty)
    return replace(empty, evaluated=len(fits), alternatives=close, rivals=rivals)
