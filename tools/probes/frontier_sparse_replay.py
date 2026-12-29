"""Independent parity reconstruction using only emitted angular distances.

Every base-to-base and base-to-para lookup can be recomputed. Swapped
attributes lack the off-diagonal comparisons and are intentionally excluded.
"""
import itertools
from collections import Counter
from statistics import median

from tools.probes.frontier_event_tensor import parity_separation
from tools.probes.frontier_geometry_audit import require
from tools.probes.frontier_sparse_events import GROUPS, VIEWS

LAYERS = ("raw_prompt", "prepared_query", "decoder_query", "l5", "decoder_read")


def similarities(pairs, group, view, layer):
    """[cue index][reference index] from an independent distance ledger."""
    def value(key):
        d = pairs[group+"."+key]["layers"][layer]
        x = d["cosine_distance"]
        return None if x is None else 1-x
    if view == "base":
        other = value("focus.base")
        return [[1., other], [other, 1.]]
    if view == "para":
        return [[value("para.0"), value("joint.1")],
                [value("joint.0"), value("para.1")]]
    raise ValueError("missing cross-attribute pairs")


def replay(matrices):
    """Enumerate both worlds via the missing bit rule, not sparse search."""
    require(len(matrices) == 3, "three axes required")
    counts = Counter()
    for left, right in itertools.combinations(matrices, 2):
        for i, j in itertools.product(range(2), repeat=2):
            a, b = left[i], right[j]
            if None in a or None in b:
                counts["missing_code"] += 2
                continue
            ranked = sorted(((min(a[u], b[v]), u ^ v) for u, v in
                             itertools.product(range(2), repeat=2)), reverse=True)
            top, second = ranked[:2]
            # Both scenes invert the completion and the truth together.
            # Do not silently attribute threshold-rounding ambiguity.
            require(abs(top[0] - .50) > 1e-10 and abs(top[0]-second[0]-.05) > 1e-10,
                    "distance precision insufficient for parity replay")
            if top[0] < .50:
                status = "weak"
            elif top[0] - second[0] <= .05:
                status = "ambiguous"
            else:
                status = "correct" if top[1] == (i ^ j) else "wrong"
            counts[status] += 2
    return counts


def verify_parity(pairs, parity_rows):
    replayed = 0
    for r in parity_rows:
        if r["view"] == "swap":
            continue
        matrices = [similarities(pairs, g, r["view"], r["layer"]) for g in r["axes"]]
        expected = replay(matrices)
        require(expected == Counter(r["counts"]), "independent parity disagreement")
        replayed += 24
    require(replayed == 4 * len(LAYERS) * 2 * 24, "incomplete parity replay")
    return replayed


def tensor_profile(pairs):
    out = {}
    for layer, view in itertools.product(LAYERS, VIEWS):
        ds = [pairs[f"{g}.focus.{view}"]["layers"][layer]["cosine_distance"]
              for g in GROUPS]
        vals = [parity_separation(x) for x in itertools.combinations(ds, 3)]
        observed = [v for v in vals if v is not None]
        out.setdefault(layer, {})[view] = dict(
            observed=len(observed), total=len(vals), zero=sum(v == 0 for v in observed),
            median=median(observed) if observed else None)
    return out
