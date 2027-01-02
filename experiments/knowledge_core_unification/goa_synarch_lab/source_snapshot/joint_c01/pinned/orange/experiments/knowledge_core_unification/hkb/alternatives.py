"""One grounded route, up to two correlated interpretations from Stream A.

Keep complete alternatives until after the learned transforms. Collapsing
two input fields first can invent cross terms that were never proposed.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256

from .contract import (
    INDEX, SPATIAL_QUERY, Query, decode, encode, keys, name, number, require,
)
from .spatial import SpatialRead

VERSION = "hkb.alternatives.v1"


@dataclass(frozen=True)
class Branch:
    identity: str
    mass: float
    dependence: str
    read: SpatialRead


@dataclass(frozen=True)
class Mixture:
    status: str
    packet_sha: str
    branches: tuple
    predictions: tuple
    skipped: tuple
    execution_permitted: bool = False

    def readout(self):
        """Keep both source fields. Each gets the same safe output and masks."""
        return tuple((b.identity, b.mass, replace(
            b.read, predictions=self.predictions,
        ).readout()) for b in self.branches)


def _parse(raw):
    obj = decode(raw)
    keys(obj, "version scope context time provenance cue64 uncertain orientations alternatives")
    require(obj.pop("version") == VERSION, "unknown alternative contract")
    items = obj.pop("alternatives")
    require(type(items) is list and 1 <= len(items) <= 2, "one or two alternatives")
    choices = {}
    for item in items:
        keys(item, "id mass dependence micro levels")
        label = name(item["id"])
        mass = number(item["mass"])
        dep = item["dependence"]
        require(label not in choices and 0 < mass <= 1, "unique alternatives with positive mass")
        require(dep in ("independent", "unknown"), "within-branch dependence")
        query = Query.parse(encode(dict(obj, version=SPATIAL_QUERY,
                                       micro=item["micro"], levels=item["levels"])))
        require(len(query.orientations) == 1, "one shared grounded orientation")
        choices[label] = mass, dep, query.wire()
    require(abs(math.fsum(v[0] for v in choices.values()) - 1) <= 1e-12,
            "normalized alternative masses")
    return choices


def _unresolved(branch, completion):
    if branch.dependence == "independent":
        return False
    soft = {i for i, _, p in branch.read.field.rows if sum(x > 0 for x in p) > 1}
    return any(sum(kind != "level" and INDEX[label] in soft for label, kind in factors) > 1
               for factors in completion.factors)


def _combine(branches):
    maps = [{x.facet: x for x in b.read.predictions} for b in branches]
    skipped = Counter()
    result = []
    for key in sorted(set.union(*(set(m) for m in maps)), key=INDEX.get):
        if not all(key in m for m in maps):
            skipped["missing_alternative"] += 1
            continue
        rows = [m[key] for m in maps]
        if any(_unresolved(b, r) for b, r in zip(branches, rows, strict=True)):
            skipped["unknown_dependence"] += 1
            continue
        # Both views must come from the same frozen rule and source generation.
        first = rows[0]
        require(all(r.factors == first.factors for r in rows), "different rules")
        p = tuple(math.fsum(b.mass * r.weights[k] for b, r in zip(branches, rows, strict=True))
                  for k in range(3))
        p = tuple(v / math.fsum(p) for v in p)
        winners = tuple(i for i, v in enumerate(p) if max(p) - v <= 1e-5)
        # A mixture of incompatible ordinal states has no single supported level.
        level = first.level if all(r.level == first.level for r in rows) else None
        result.append(replace(first, weights=p, candidates=winners, level=level))
    return tuple(result), tuple(sorted(skipped.items()))


def read_alternatives(body, packet):
    choices = _parse(packet)
    branches = tuple(Branch(label, mass, dep, body.spatial(query))
                     for label, (mass, dep, query) in sorted(choices.items()))
    digest = sha256(encode(_choices_as_wire(choices))).hexdigest()
    first = branches[0].read
    require(all(b.read.pins == first.pins and b.read.evidence.pins == first.evidence.pins
                for b in branches), "mixed generations")
    predictions, skipped = _combine(branches)
    if predictions:
        status = "inferred"
    elif skipped:
        status = "uncertain"
    else:
        status = first.status if first.status != "inferred" else "unknown"
    # Do not expose an apparently decisive conditional forecast through a
    # secondary endpoint when the aggregate had to withhold it.
    safe = tuple(replace(b, read=replace(b.read, predictions=(), status="input",
                                          route="alternative")) for b in branches)
    return Mixture(status, digest, safe, predictions, skipped)


def _choices_as_wire(choices):
    return [[label, mass, dep, decode(q)] for label, (mass, dep, q) in sorted(choices.items())]
