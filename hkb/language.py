"""Learn a small language of executable two-role expressions from audited laws."""
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from typing import Callable
from itertools import product
import numpy as np
from .core import digest
from .panels import Origin
from .temporal import rms
from .theories import FIT
from .witness import Source, Unresolved

UNARY = {"abs": np.abs, "sq": np.square, "cube": lambda x, out=None: np.multiply(x*x, x, out=out)}
BINARY = {"+": np.add, "-": np.subtract, "*": np.multiply}
X, Y = ("x",), ("y",)
ROLES = (X, Y)


def node(op, *args):
    if op in ("+", "*"):
        args = tuple(sorted(args))
    return (op, *args)


def calls(t):
    return int(len(t) > 1)+sum(calls(s) for s in t[1:])


def bind(t, x, y):
    """Substitute roles without name capture, restoring commutative order."""
    if t in ROLES:
        return x if t == X else y
    return node(t[0], *(bind(a, x, y) for a in t[1:]))


def pretty(t):
    op = t[0]
    if t in ROLES:
        return op
    if op in BINARY:
        return f"({pretty(t[1])} {op} {pretty(t[2])})"
    label = op[:9] if op.startswith("@") else op
    return label+"("+", ".join(map(pretty, t[1:]))+")"


def _parts(t):
    yield t
    for a in t[1:]:
        yield from _parts(a)


def _associations(t):
    """One exact associative rotation at any position. No data-based rewriting."""
    op = t[0]
    if op in ("+", "*"):
        for a, b in (t[1:], t[1:][::-1]):
            if a[0] == op:
                for u, v in (a[1:], a[1:][::-1]):
                    yield node(op, u, node(op, v, b))
    for j, a in enumerate(t[1:]):
        for other in _associations(a):
            args = list(t[1:])
            args[j] = other
            yield node(op, *args)


def _used(t):
    return {p[0] for p in _parts(t) if p[0].startswith("@")}


def _validate(t, known):
    if type(t) is not tuple or not t or type(t[0]) is not str:
        raise ValueError("invalid expression")
    if t in ROLES:
        return
    op = t[0]
    if op in known:
        if t[1:] not in (ROLES, ROLES[::-1]):
            raise ValueError("a library call binds two distinct input roles")
    elif op not in (*UNARY, *BINARY) or len(t) != (2 if op in UNARY else 3):
        raise ValueError("bad operator or arity")
    for a in t[1:]:
        _validate(a, known)


def _values(t, x):
    if t in ROLES:
        return x[:, int(t == Y)]
    op = t[0]
    a = _values(t[1], x)
    return UNARY[op](a) if op in UNARY else BINARY[op](a, _values(t[2], x))


def _matrix(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite pairs of dimensionless roles")
    return x


def _receipt(x):
    return sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True)
class Definition:
    body: tuple
    origin: Origin
    proofs: tuple
    saving: int

    @property
    def name(self):
        return "@"+digest(["hkb.expression.1", self.body, self.proofs])


@dataclass(frozen=True)
class Challenge:
    """Candidate input pairs and a live readout on the study apparatus."""
    menu: np.ndarray
    read: Callable
    policy: str = "spread"


@dataclass(frozen=True)
class Decision:
    status: str
    tested: int
    direct: Origin
    origin: Origin
    expression: tuple = ()
    coefficients: tuple = ()
    errors: tuple = ()
    question: tuple = ()

    @property
    def key(self):
        return digest(["hkb.syntax.1", self.status, self.expression, self.coefficients,
                       sorted(self.origin.groups), sorted(self.origin.facts), self.errors])


@dataclass(frozen=True)
class Language:
    definitions: tuple = ()
    excluded: frozenset = frozenset()

    def __post_init__(self):
        known = {}
        for d in self.definitions:
            _validate(d.body, known)
            if d.name in known or not d.proofs or not d.origin.groups:
                raise ValueError("invalid operator evidence")
            for name in _used(d.body):
                parent = known[name].origin
                if parent.merge(d.origin) != d.origin:
                    raise ValueError("missing inherited evidence")
            known[d.name] = d

    @property
    def live(self):
        return {d.name: d for d in self.definitions if not self.excluded & d.origin.groups}

    def without(self, source):
        # A local source may belong only to a fitted law outside this library.
        if not isinstance(source, str) or not source.strip():
            raise ValueError("invalid source")
        return replace(self, excluded=self.excluded | {source})

    def expand(self, t):
        defs = self.live
        if _used(t)-defs.keys():
            raise Unresolved("unavailable_operator")
        _validate(t, defs)

        @lru_cache(None)
        def walk(a):
            if a[0] in defs:
                return bind(walk(defs[a[0]].body), *a[1:])
            return node(a[0], *(walk(b) for b in a[1:]))
        return walk(t)

    def predict(self, result, x):
        if result.status != "conditional" or result.origin.groups & self.excluded:
            raise Unresolved("unavailable_law")
        b, g = result.coefficients
        with np.errstate(over="raise", invalid="raise"):
            return b+g*_values(self.expand(result.expression), _matrix(x))

    def study(self, source, train, audits, *, budget=12000, reuse=False, challenge=None):
        """One discovery block and two held-out audits. Never refit on failure."""
        if (not isinstance(source, Source) or len(audits) != 2 or type(budget) is not int
                or type(reuse) is not bool or not 2 <= budget <= 500000 or source.groups & self.excluded):
            raise ValueError("invalid study")
        blocks, seen = [], set()
        for pair in (train, *audits):
            x = _matrix(pair[0]).copy()
            y = np.array(pair[1], dtype=float, copy=True)
            if y.shape != (len(x),) or len(x) < 12 or not np.isfinite(y).all():
                raise ValueError("invalid response")
            keys = set(map(tuple, x.tolist()))
            if seen & keys:
                raise ValueError("repeated input across discovery and audit")
            seen.update(keys)
            blocks.append((x, y))
        direct = Origin(source.groups, frozenset(_receipt(row+0.) for x, _ in blocks for row in x),
                        frozenset(_receipt(np.column_stack((x, y))) for x, y in blocks))
        for d in self.live.values():
            direct.separate(d.origin)
        question = ()

        def ask(predict):
            nonlocal direct, question
            menu = _matrix(challenge.menu).copy()
            if (challenge.policy not in ("spread", "first") or len(menu) < 12
                    or len(set(map(tuple, menu.tolist()))) != len(menu)):
                raise ValueError("need a distinct challenge menu and a valid policy")
            values = predict(menu)
            order = (np.arange(len(menu)) if challenge.policy == "first" else
                     np.argsort(-np.ptp(values, axis=0), kind="stable"))
            chosen = menu[order[:12]]
            question = tuple(order[:12].tolist())
            rows = frozenset(_receipt(row+0.) for row in chosen)
            all_prior = direct.merge(*(d.origin for d in self.live.values()))
            if rows & all_prior.subjects:
                raise ValueError("challenge reuses a known input")
            answer = np.asarray(challenge.read(chosen.copy()), dtype=float)
            if answer.shape != (12,) or not np.isfinite(answer).all():
                raise ValueError("invalid challenge response")
            stamp = _receipt(np.column_stack((chosen, answer)))
            direct = direct.merge(Origin(frozenset(), rows, frozenset([stamp])))
            return np.sqrt(np.mean((values[:, order[:12]]-answer)**2, axis=1))

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            status, tested, expr, coef, errors = _search(
                self, *blocks[0], budget, reuse, ask if challenge is not None else None)
            origin = direct
            if expr:
                origin = direct.merge(*(self.live[k].origin for k in _used(expr)))
                body = self.expand(expr)
                errors += tuple(rms(coef[0]+coef[1]*_values(body, x)-y)
                                for x, y in blocks[1:])
                if max(errors) > FIT:
                    status = "audit_failed"
        return Decision(status, tested, direct, origin, expr, coef, errors, question)

    def induce(self, studies, *, whole=False, reassociate=True):
        """Select non-overlapping profitable templates or cache full solutions."""
        candidates = {}
        direct = Origin(frozenset(), frozenset(), frozenset())
        for s in studies:
            if s.status != "conditional" or self.excluded & s.origin.groups:
                continue
            _validate(s.expression, self.live)
            direct = direct.separate(s.direct)
            root = self.expand(s.expression) if whole else s.expression
            variants = {root}
            if reassociate and not whole:
                variants.update(_associations(root))
            for variant in sorted(variants):
                for part in sorted(set(_parts(variant))):
                    if whole != (part == variant):
                        continue
                    if calls(part) < 2 or not set(ROLES) <= set(_parts(part)):
                        continue
                    flipped = bind(part, Y, X)
                    body = min(part, flipped)
                    context = bind(variant, Y, X) if body != part else variant
                    candidates.setdefault(body, {}).setdefault(s.key, (context, s))
        available = []
        for body, records in candidates.items():
            n = len({v[0] for v in records.values()})
            cost = calls(body)
            saving = n*(cost-1)-cost
            if whole or (n >= 3 and saving > 0):
                available.append((-saving, body, records))
        added, reserved = [], set()
        existing = {d.body for d in self.definitions}
        for negative, body, records in sorted(available):
            if reserved & records.keys() or body in existing:
                continue
            sources = [v[1].origin for v in records.values()]
            origin = sources[0].merge(*sources[1:])
            added.append(Definition(body, origin, tuple(sorted(records)), -negative))
            reserved.update(records)
        return replace(self, definitions=self.definitions+tuple(added))


# A level contains vectorized blocks of programs. Each child is an earlier
# column number. Decode only the surviving programs into explicit trees.
@lru_cache(32)
def _plan(names, budget):
    levels, programs = [(0, 2)], []
    total = 2
    for size in range(1, 5):
        blocks = []
        start = total

        def emit(op, i, j=None):
            nonlocal total
            take = min(len(i), budget-total)
            if take:
                blocks.append((total, op, i[:take], j[:take] if j is not None else None))
                total += take

        if size == 1:
            for name in names:
                emit(name, np.array([0, 1]), np.array([1, 0]))
        for op in UNARY:
            emit(op, np.arange(*levels[size-1]))
        for i in range(size):
            j = size-1-i
            for op in BINARY:
                if i > j and op != "-":
                    continue
                a, b = np.arange(*levels[i]), np.arange(*levels[j])
                if i == j and op != "-":
                    p, q = np.triu_indices(len(a))
                    emit(op, a[p], b[q])
                else:
                    emit(op, np.repeat(a, len(b)), np.tile(b, len(a)))
        levels.append((start, total))
        programs.append(tuple(blocks))
        if total == budget:
            break
    return tuple(levels), total, tuple(programs)


def _search(language, x, y, budget, reuse, ask):
    live = language.live
    levels, total, programs = _plan(tuple(live), budget)
    data = np.empty((total, len(x)))
    data[:2] = x.T
    instructions = []
    center = y.mean()
    residual = y-center
    if rms(residual) <= FIT:
        return "no_excitation", 0, (), (), ()

    def tree(k):
        if k < 2:
            return ROLES[k]
        for offset, op, left, right in reversed(instructions):
            if offset <= k:
                i = k-offset
                a = tree(left[i])
                return node(op, a) if right is None else node(op, a, tree(right[i]))
        raise RuntimeError("invalid program")

    for level, (lo, hi) in enumerate(levels):
        if level:
            # Generate blocks from the cached plan for this exact vocabulary.
            for start, op, a, b in programs[level-1]:
                instructions.append((start, op, a, b))
                dest = data[start:start+len(a)]
                if op in live:
                    body = language.expand(live[op].body)
                    dest[:] = [_values(body, x), _values(body, x[:, ::-1])]
                elif op in UNARY:
                    UNARY[op](data[a], out=dest)
                else:
                    BINARY[op](data[a], data[b], out=dest)
        z = data[lo:hi]
        means = z.mean(axis=1)
        z = z-means[:, None]
        norm = np.einsum("ij,ij->i", z, z)
        gain = (z@residual)/np.maximum(norm, 1e-12)
        error = np.sqrt(np.mean((gain[:, None]*z-residual)**2, axis=1))
        ok = np.flatnonzero((norm > 1e-10) & (error <= FIT))
        if not len(ok):
            continue
        # Choose a deterministic balanced representation among numerical ties.
        if len(ok) > 128:
            return "ambiguous", hi, (), (), ()
        def preference(i):
            t = tree(lo+i)
            imbalance = sum(abs(calls(p[1])-calls(p[2])) for p in _parts(t) if len(p) == 3)
            return (-len(_used(t)) if reuse else 0, imbalance, i)

        def winner():
            tied = ok[error[ok] <= min(error[ok])+1e-10]
            return min(tied, key=preference)

        def coef(i):
            return float(center-gain[i]*means[i]), float(gain[i])

        # Multiple syntaxes for the same calibrated function are common.
        # Probe disagreement without consulting any held-out answers.
        probes = np.array(list(product((-.91, -.33, .18, .72, 1.09), repeat=2)))

        def response(i, grid):
            b, g = coef(i)
            return b+g*_values(language.expand(tree(lo+i)), grid)

        def disagree(win):
            best = response(win, probes)
            return any(rms(response(i, probes)-best) > FIT for i in ok if i != win)

        win = winner()
        extra = ()
        if disagree(win):
            if ask is None:
                return "ambiguous", hi, (), (), ()
            errors = ask(lambda grid: np.stack([response(i, grid) for i in ok]))
            scores = dict(zip(ok, errors))
            ok = ok[errors <= FIT]
            if not len(ok):
                return "refuted", hi, (), (), ()
            win = winner()
            if disagree(win):
                return "ambiguous", hi, (), (), ()
            extra = (float(scores[win]),)
        return "conditional", hi, tree(lo+win), coef(win), (float(error[win]), *extra)
    return "budget" if total == budget else "no_fit", total, (), (), ()
