"""03.3.2. Prompt-local identity keys and carrier-averaged clause values.

The scaffold is inherited from 03.3.1. No vocabulary columns, target labels,
single-attribute vectors, teacher states or generated tokens enter the route.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from tools.probes.frontier_role_index_contract import blend, trace, unit
from tools.probes.frontier_sparse_events import (
    Event, SparseEvents, dot, intervene, normalized, route, split_frame)


@dataclass(frozen=True)
class Factors:
    identity: tuple
    clause: tuple
    value: tuple
    identity_effect: tuple
    value_effect: tuple
    mixed: tuple
    row: int


def average(a, b):
    return tuple((x+y)/2 for x, y in zip(a, b, strict=True))


def contrast(a, b):
    return tuple((x-y)/2 for x, y in zip(a, b, strict=True))


def separate(prompt, encode):
    """Match using the original 03.3.1 route. Change only the key span.

    Make a two-by-two table of WHOLE clause traces. Average each description
    over both possible carriers. The value retains the rest of the clause.
    """
    q, mixed, receipt = route(prompt, encode)
    if mixed is None:
        return q, None, receipt
    parts, _ = split_frame(prompt)
    words = [clause.split() for _, clause in parts]
    j = next(i for i, (a, b) in enumerate(zip(*words, strict=True))
             if a.casefold() != b.casefold())
    codes, events, grid = {}, [], []
    for i, (key, _) in enumerate(parts):
        if words[i][j] != key:
            raise ValueError("key span mismatch")
        row = []
        for sentence in words:
            carrier = sentence.copy()
            carrier[j] = key
            row.append(normalized(trace(encode(" ".join(carrier)))))
        grid.append(row)
        codes["id"+str(i)] = trace(encode(key))
        events.append(Event("local", str(i), "describe",
                            (("identity", "id"+str(i)), ("value", "v"+str(i)))))
    values = [average(*column) for column in zip(*grid, strict=True)]
    if any(math.hypot(*v) <= 1e-12 for v in values):
        return q, None, {"status": "degenerate_value"}
    codes.update(v0=values[0], v1=values[1])
    bank = SparseEvents(codes, events)
    s = receipt["selected_row"]
    links = dict(bank.rows[s].links)
    identity_effect = contrast(average(*grid[s]), average(*grid[1-s]))
    value_effect = contrast(values[s], values[1-s])
    err = math.dist(mixed, tuple(x+y for x, y in zip(identity_effect, value_effect, strict=True)))
    if err > 1e-10:
        raise ValueError("factor reconstruction mismatch")
    f = Factors(bank.codes[links["identity"]], grid[s][s], bank.codes[links["value"]],
                identity_effect, value_effect, mixed, s)
    return q, f, dict(receipt, reconstruction=err, id_norm=math.hypot(*identity_effect),
                      value_norm=math.hypot(*value_effect))


def tangent(v, direction):
    d = dot(v, direction)
    return tuple(x-d*y for x, y in zip(v, direction, strict=True))


def apply(base, prompt, arm, encode):
    """Keep the original question and the length of the projected event term."""
    if arm in ("stock", "query", "bound"):
        result, info = intervene(base, prompt, arm, encode)
        return result, info, None
    if arm not in ("factor", "reversed"):
        raise ValueError("unknown arm")
    q, factors, info = separate(prompt, encode)
    if factors is None:
        return blend(base, (q,) if q is not None else ()), info, None
    u = unit(base)
    budget = math.hypot(*tangent(factors.mixed, u))
    payload = tangent(factors.value_effect, u)
    norm = math.hypot(*payload)
    if norm <= .02 or budget <= 1e-12:
        return blend(base, (q,)), dict(info, status="weak_value", budget=budget,
                                       projected=norm, delivered=0.), factors
    scale = (1 if arm == "factor" else -1) * budget / norm
    term = tuple(scale*x for x in payload)
    return blend(base, (q, term)), dict(info, budget=budget, projected=norm,
                                       delivered=math.hypot(*term)), factors
