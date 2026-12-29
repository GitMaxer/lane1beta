"""Recover within-family contrasts from the 15 published angular distances.

Everything here is descriptive. These computations cannot change Flat.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from statistics import median

from tools.probes.frontier_factor_panel import CELLS, EDGES, FAMILIES, VIEWS
from tools.probes.frontier_geometry_audit import finite_nonneg, require
from tools.probes.frontier_sparse_replay import replay


def unpack(values, present=None):
    """Cosine Gram matrix. An unavailable observation has no diagonal either."""
    require(isinstance(values, list) and len(values) == len(EDGES), "angular count")
    g = [[None for _ in CELLS] for _ in CELLS]
    valid = set()
    for (i, j), d in zip(EDGES, values, strict=True):
        if d is not None:
            require(finite_nonneg(d) and d <= 2, "invalid angular distance")
            valid.update((i, j))
            g[i][j] = g[j][i] = 1-d
    if present is not None:
        require(len(present) == len(CELLS), "support count")
        valid = {i for i, observed in enumerate(present) if observed}
    for i in valid:
        g[i][i] = 1.
    for i, j in EDGES:
        require((g[i][j] is not None) == (i in valid and j in valid),
                "impossible angular availability")
    return g


def axis(g, a, b, c, d):
    """Cosine of (unit_a - unit_b) with (unit_c - unit_d)."""
    if any(g[i][i] is None for i in (a, b, c, d)):
        return None
    ab, cd = 2*(1-g[a][b]), 2*(1-g[c][d])
    if min(ab, cd) <= 1e-12:
        return None
    v = math.fsum((g[a][c], -g[a][d], -g[b][c], g[b][d])) / math.sqrt(ab*cd)
    require(abs(v) < 1.0001, "impossible directional cosine")
    return min(1., max(-1., v))


def report(values):
    actual = [v for v in values if v is not None]
    return dict(total=len(values), observed=len(actual),
                median=median(actual) if actual else None,
                positive=sum(x > 1e-10 for x in actual))


def factorial(g):
    """Squared norms of the two main effects and interaction on unit states.

    Drop the common mean. Retain the total variation as well as fractions
    so an almost constant code is not mistaken for a strong representation.
    """
    if any(g[i][i] is None for i in range(4)):
        return None
    ids, props, inter = (1, -1, 1, -1), (1, -1, -1, 1), (1, 1, -1, -1)
    def inner(x, y):
        return math.fsum(x[i]*y[j]*g[i][j] for i, j in itertools.product(range(4), repeat=2))/16
    powers = [inner(x, x) for x in (ids, props, inter)]
    require(min(powers) >= -1e-10, "negative factorial energy")
    a, b, c = [max(0., n) for n in powers]
    total = a+b+c
    require(total <= 1+1e-10, "impossible centered energy")
    cosine = None
    if min(a, b) > 1e-12:
        cosine = inner(ids, props)/math.sqrt(a*b)
        require(abs(cosine) < 1.0001, "impossible main-effect cosine")
        cosine = max(-1., min(1., cosine))
    return dict(total=total, identity=a, attribute=b, interaction=c, cosine=cosine)


def decomposition(matrices):
    cells = [factorial(g) for g in matrices]
    valid = [row for row in cells if row is not None]
    energy = {s: math.fsum(row[s] for row in valid)
              for s in ("total", "identity", "attribute", "interaction")}
    shares = {s: energy[s]/energy["total"] if energy["total"] > 1e-12 else None
              for s in ("identity", "attribute", "interaction")}
    alignment = report([None if r is None or r["cosine"] is None else abs(r["cosine"])
                        for r in cells])
    return dict(total=len(cells), observed=len(valid), energy=energy,
                shares=shares, abs_alignment=alignment)


def profile(matrices):
    """Cell order A0,B1,A1,B0,A0',B1'. Identities A/B, properties 0/1."""
    choices, order = Counter(), Counter()
    identity, attribute, id_change, value_change, reorder = [], [], [], [], []
    for g in matrices:
        # A0-B0 vs A1-B1, and A0-A1 vs B0-B1. Each holds one factor fixed.
        identity.append(axis(g, 0, 3, 2, 1))
        attribute.append(axis(g, 0, 2, 3, 1))
        for i in (0, 1):
            same_id, same_value = g[i+2][i], g[i+2][1-i]
            if same_id is None or same_value is None:
                choices["missing"] += 1
            elif abs(same_id-same_value) <= 1e-10:
                choices["tie"] += 1
            else:
                choices["identity" if same_id > same_value else "attribute"] += 1
            para = g[i+4][i]
            if same_id is None or para is None:
                order["missing"] += 1
            elif abs(para-same_id) <= 1e-10:
                order["tie"] += 1
            else:
                order["closer" if para > same_id else "farther"] += 1
            for bucket, sim in ((id_change, same_value), (value_change, same_id),
                                (reorder, para)):
                bucket.append(None if sim is None else 1-sim)
    return dict(decomposition=decomposition(matrices), nearest=dict(choices), order=dict(order), identity_axis=report(identity),
                property_axis=report(attribute), identity_change=report(id_change),
                property_change=report(value_change), reorder=report(reorder))


def parity_counts(matrices, *, floor=.5, gap=.05):
    """Reproduce even/odd completions and expose the double-inversion alias.

    In a parity world, retrieving BOTH known identities incorrectly can
    still yield the right missing bit. Record that separately.
    """
    require(len(matrices) == 3, "three axes")
    counts = Counter()
    for x, y in itertools.combinations(matrices, 2):
        for i, j in itertools.product(range(2), repeat=2):
            a, b = x[i], y[j]
            if None in a or None in b:
                counts["missing_code"] += 2
                continue
            ranked = sorted(((min(a[u], b[v]), u, v)
                             for u, v in itertools.product(range(2), repeat=2)), reverse=True)
            score, u, v = ranked[0]
            if score < floor:
                status = "weak"
            elif score-ranked[1][0] <= gap:
                status = "ambiguous"
            else:
                status = ("aligned", "wrong", "both_flipped")[(u != i)+(v != j)]
            counts[status] += 2
    if floor == .5 and gap == .05:
        collapsed = counts.copy()
        collapsed["correct"] = collapsed.pop("aligned", 0) + collapsed.pop("both_flipped", 0)
        require(collapsed == replay(matrices), "independent parity mismatch")
    return counts


def parity_report(groups, gap=.05):
    out = {}
    for view, start in zip(VIEWS, (0, 2, 4), strict=True):
        bins = Counter()
        for subset in itertools.combinations(FAMILIES[:4], 3):
            matrices = [[g[start][:2], g[start+1][:2]] for g in (groups[s] for s in subset)]
            bins.update(parity_counts(matrices, gap=gap))
        require(sum(bins.values()) == 96, "parity support")
        out[view] = dict(bins)
    return out


def summarize(groups):
    return dict(original=profile([groups[s] for s in FAMILIES[:4]]),
                transfer=profile([groups[s] for s in FAMILIES[4:6]]),
                primary=profile([groups[s] for s in FAMILIES[:6]]),
                stress=profile([groups[s] for s in FAMILIES[6:]]),
                parity=parity_report(groups),
                sensitivity={str(gap): parity_report(groups, gap) for gap in (.025, .075)})
