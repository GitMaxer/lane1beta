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
    if expr[0] == "interaction":
        _, base, i, j, gain = expr
        return f"{label(base)} + ({gain:.8g})*dU(x)^{i}*dU(y)^{j}"
    if expr == ADDITIVE:
        return "U(x) + U(y) - U(0)"
    return pretty(expr)


def predict_all(symbol, expressions, rows):
    x, y = ports(rows).T
    values = symbol.values(int(4*max(x.max(), y.max())))

    def compute(expr):
        if expr == ADDITIVE:
            return values[x]+values[y]-values[0]
        if expr[0] == "interaction":
            _, base, i, j, gain = expr
            return compute(base)+gain*(values[x]-values[0])**i*(values[y]-values[0])**j
        return values[index(expr[1], x, y)]
    return np.column_stack([compute(expr) for expr in expressions])


def separate(predictions, tolerance, *, plan=False):
    """Minimise worst-case survivor count for a bounded scalar error."""
    a = np.sort(predictions, axis=1)
    worst = _worst(a, tolerance)
    pairs = np.zeros(len(a), dtype=int)
    margin = np.zeros(len(a))
    for j in range(1, a.shape[1]):
        d = a[:, j:]-a[:, :-j]
        pairs += (d <= 2*tolerance).sum(axis=1)
        margin += np.minimum(d, 1.).sum(axis=1)
    # Prefer few unresolved pairs, then large margins with deterministic ties.
    keys = (np.arange(len(a)), -(2*margin).round(9), pairs, worst)
    if plan and len(a) > 1:
        keys += (_lookahead(predictions, tolerance),)
    return int(np.lexsort(keys)[0])


def disjoint_witnesses():
    """Find a three-question lower bound from three disjoint difference masks."""
    from itertools import combinations
    x, y = np.indices((LIMIT+1, LIMIT+1))
    tables = {e: index(e[1], x, y) for e in grammar() if e != ADDITIVE}
    result = {}
    for focus, table in tables.items():
        masks = {e: int.from_bytes(np.packbits(t != table).tobytes(), "big")
                 for e, t in tables.items() if e != focus}
        for a, b, c in combinations(masks, 3):
            p, q, r = masks[a], masks[b], masks[c]
            if p and q and r and not (p & q or p & r or q & r):
                result[focus] = (a, b, c)
                break
    return result


def _worst(a, tolerance):
    worst = np.ones(len(a), dtype=int)
    for span in range(1, a.shape[1]):
        match = np.any(a[:, span:]-a[:, :-span] <= 2*tolerance, axis=1)
        if not match.any():
            break
        worst[match] = span+1
    return worst


def _lookahead(predictions, tolerance):
    """Minimax over contiguous ambiguity sets and the best remaining question."""
    counts = np.ones(len(predictions), dtype=int)
    cache = {}
    for row, values in enumerate(predictions):
        order = np.argsort(values)
        ordered = values[order]
        stops = np.searchsorted(ordered, ordered+2*tolerance, side="right")
        for start, end in enumerate(stops):
            if end-start <= counts[row] or (start and stops[start-1] == end):
                continue
            key = tuple(sorted(order[start:end].tolist()))
            if key not in cache:
                buckets = _worst(np.sort(predictions[:, key], axis=1), tolerance)
                cache[key] = np.argsort(buckets)[:2], buckets
            choices, buckets = cache[key]
            best = choices[0] if choices[0] != row else choices[1]
            counts[row] = max(counts[row], buckets[best])
    return counts
