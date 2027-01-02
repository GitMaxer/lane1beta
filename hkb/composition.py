"""Finite two-port grammar with an induced unary primitive."""
from functools import lru_cache
import numpy as np
from .language import X, Y, pretty
from .validity import matrix

LIMIT = 127
BINARY = {"+": np.add, "gap": lambda x, y: abs(x-y), "min": np.minimum, "max": np.maximum}


def ports(rows):
    a = matrix(rows, 2)
    if np.any((a < 0) | (a > LIMIT) | (a != np.floor(a))):
        raise ValueError("two nonnegative integer controls up to 127 required")
    if len(set(map(tuple, a))) != len(a):
        raise ValueError("repeated intervention")
    return a.astype(int)


def index(tree, x, y):
    if tree in (X, Y):
        return x if tree == X else y
    op, a, b = tree
    return BINARY[op](index(a, x, y), index(b, x, y))


SUM = ("U", ("+", X, Y))
ADDITIVE = ("superpose", X, Y)


@lru_cache(maxsize=1)
def grammar():
    """Grow expressions bottom up, merging equal tables on the entire domain."""
    x, y = np.indices((LIMIT+1, LIMIT+1), dtype=np.int16)
    tables = {X: x, Y: y}
    levels = [(X, Y)]
    seen = {a.tobytes() for a in tables.values()}
    expressions = []
    for depth in range(1, 4):
        level = []
        for i in range(depth):
            for a in levels[i]:
                for b in levels[depth-1-i]:
                    if a > b:
                        continue
                    for op, fn in BINARY.items():
                        result = fn(tables[a], tables[b])
                        key = result.tobytes()
                        if key in seen:
                            continue
                        seen.add(key)
                        tree = (op, a, b)
                        tables[tree] = result
                        level.append(tree)
                        # Structural assumption: exchangeable ports in isolation.
                        if (np.array_equal(result[:, 0], x[:, 0]) and
                                np.array_equal(result[0], y[0])):
                            expressions.append(("U", tree))
        levels.append(level)
    return tuple(expressions)+(ADDITIVE,)


def label(expr):
    if expr == ADDITIVE:
        return "U(x) + U(y) - U(0)"
    return pretty(expr)


def predict_all(symbol, expressions, rows):
    x, y = ports(rows).T
    values = symbol.values(int(4*max(x.max(), y.max())))
    return np.column_stack([values[x]+values[y]-values[0] if expr == ADDITIVE
                            else values[index(expr[1], x, y)] for expr in expressions])


def separate(predictions, tolerance):
    """Minimise worst-case survivor count for a bounded scalar error."""
    a = np.sort(predictions, axis=1)
    worst = np.ones(len(a), dtype=int)
    for span in range(1, a.shape[1]):
        worst[np.any(a[:, span:]-a[:, :-span] <= 2*tolerance, axis=1)] = span+1
    # Prefer few unresolved pairs, then large margins with deterministic ties.
    diffs = abs(a[:, :, None]-a[:, None, :])
    pairs = (diffs <= 2*tolerance).sum(axis=(1, 2))
    margin = np.minimum(diffs, 1.).sum(axis=(1, 2))
    return int(np.lexsort((np.arange(len(a)), -margin.round(9), pairs, worst))[0])
