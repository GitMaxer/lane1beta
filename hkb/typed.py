"""Role binding and small exact ring certificates over the U11 vocabulary."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
import numpy as np
from .language import UNARY, BINARY, X, Y, node
from .measurement import _dimension
from .panels import Origin
from .temporal import rms
from .theories import FIT
from .validity import matrix
from .witness import Unresolved


def substitute(tree, left, right):
    if tree in (X, Y):
        return left if tree == X else right
    return node(tree[0], *(substitute(child, left, right) for child in tree[1:]))


def polynomial(t):
    """Integer coefficients over formal variables. abs is an opaque function."""
    def add(a, b, sign=1):
        out = defaultdict(int, a)
        for k, v in b.items():
            out[k] += sign*v
        return {k: v for k, v in out.items() if v}

    def mul(a, b):
        out = defaultdict(int)
        for u, i in a.items():
            for v, j in b.items():
                out[tuple(sorted(u+v))] += i*j
        return {k: v for k, v in out.items() if v}

    def walk(expr):
        op = expr[0]
        if len(expr) == 1 and op not in (*UNARY, *BINARY):
            return {(("var", op),): 1}
        if op not in (*UNARY, *BINARY) or len(expr) != (2 if op in UNARY else 3):
            raise ValueError("expand operators before checking")
        a = walk(expr[1])
        if op == "abs":
            return {(("abs", tuple(sorted(a.items()))),): 1} if a else {}
        if op in ("sq", "cube"):
            square = mul(a, a)
            return square if op == "sq" else mul(square, a)
        b = walk(expr[2])
        return mul(a, b) if op == "*" else add(a, b, 1 if op == "+" else -1)

    return tuple(sorted(walk(t).items()))


def dimension(t, units):
    if len(t) == 1:
        return _dimension(units[int(t[0])])
    op = t[0]
    a = dimension(t[1], units)
    if op in UNARY:
        return tuple(v*{"abs": 1, "sq": 2, "cube": 3}[op] for v in a)
    b = dimension(t[2], units)
    if op == "*":
        return tuple(i+j for i, j in zip(a, b))
    if op not in ("+", "-") or a != b:
        raise ValueError("incompatible dimensions")
    return a


def evaluate(t, x):
    if len(t) == 1:
        return x[:, int(t[0])]
    fn = UNARY[t[0]] if t[0] in UNARY else BINARY[t[0]]
    return fn(*(evaluate(c, x) for c in t[1:]))


@dataclass(frozen=True)
class Binding:
    name: str
    roles: tuple
    operation: str
    units: tuple
    target: str
    mode: str
    coefficients: tuple
    origin: Origin
    tested: int
    rejected: int

    def predict(self, language, x, *, units, mode):
        if self.origin.groups & language.excluded or self.name not in language.live:
            raise Unresolved("withdrawn_binding")
        if units != self.units or mode != self.mode:
            raise Unresolved("different_instruments")
        tree = expand(language, self.name, self.roles, self.operation)
        b, g = self.coefficients
        return b+g*evaluate(tree, matrix(x, len(units)))


    def checked(self, language, x, charts, *, units, mode):
        """Require a chart for every invoked macro, including swapped arguments."""
        x = matrix(x, len(units))
        values = self.predict(language, x, units=units, mode=mode)
        accepted = np.ones(len(x), bool)

        def visit(t):
            name = t[0]
            if name in language.live:
                chart = charts.get(name)
                if chart is None or chart.law != name:
                    raise Unresolved("missing_operator_domain")
                roles = tuple(int(a[0]) for a in t[1:])
                applied = chart.inspect(x[:, roles], units=tuple(units[i] for i in roles),
                                        mode=mode, withdrawn=language.excluded)
                accepted[:] &= applied.accepted
                visit(substitute(language.live[name].body, *t[1:]))
            else:
                for a in t[1:]:
                    visit(a)

        visit((self.name, *((str(i),) for i in self.roles[:2])))
        return np.where(accepted, values, np.nan)


def expand(language, name, roles, operation):
    t = language.expand((name, X, Y))
    rows = tuple((str(k),) for k in roles)
    t = substitute(t, *rows[:2])
    return node(operation, t, rows[2]) if operation else t


def bind_roles(language, train, audits, target, *, arities=(2, 3)):
    """Learn a direct binary call or binary call extended with a third role."""
    if len(audits) != 2 or not arities or not set(arities) <= {2, 3}:
        raise ValueError("invalid study")
    origin = train.origin
    for b in audits:
        if b.units != train.units or b.mode != train.mode or len(set(b.inputs)) < 12:
            raise ValueError("invalid witness")
        origin = origin.separate(b.origin)
    if language.excluded & origin.groups or len(set(train.inputs)) < 12:
        raise Unresolved("unavailable_opening")
    for d in language.live.values():
        origin.separate(d.origin)
    x, y = np.asarray(train.inputs), np.asarray(train.outputs)
    out = _dimension(target)
    seen, fits = set(), []
    tested = rejected = 0
    for name in language.live:
        for arity in arities:
            for roles in permutations(range(len(train.units)), arity):
                for op in (("",) if arity == 2 else ("+", "-", "*")):
                    t = expand(language, name, roles, op)
                    try:
                        possible = dimension(t, train.units) == out
                    except ValueError:
                        possible = False
                    if not possible:
                        rejected += 1
                        continue
                    key = polynomial(t)
                    if key in seen:
                        continue
                    seen.add(key)
                    tested += 1
                    z = evaluate(t, x)
                    design = np.column_stack((np.ones(len(z)), z))
                    c, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-10)
                    if rank == 2 and rms(design@c-y) <= FIT:
                        fits.append((name, roles, op, tuple(c.tolist())))
    if len(fits) != 1:
        raise Unresolved("ambiguous" if fits else "no_fit")
    name, roles, op, coefficients = fits[0]
    fit = Binding(name, roles, op, train.units, target, train.mode, coefficients,
                  origin.merge(language.live[name].origin), tested, rejected)
    for b in audits:
        if rms(fit.predict(language, b.inputs, units=b.units, mode=b.mode)-b.outputs) > FIT:
            raise Unresolved("failed_witness")
    return fit
