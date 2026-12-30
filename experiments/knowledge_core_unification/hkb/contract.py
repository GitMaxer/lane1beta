"""Versioned JSON boundary for router queries and paired external observations."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from ..hmce.schema import INDEX, LABELS
from ..microfield.geometry import Microfield

QUERY = "hkb.query.v1"
EVENT = "hkb.event.v1"
SPATIAL_QUERY = "hkb.query.v2"
SPATIAL_EVENT = "hkb.event.v2"
READ = "hkb.read.v1"
MAX_BYTES = 65536
# Generated trusted read frames may contain thousands of source receipts.
# Keep input packet limits unchanged; this bound is only for nested outputs.
MAX_READ_BYTES = 4 << 20
MAX_SAFE_INT = (1 << 53) - 1


def require(test, why):
    if not test:
        raise ValueError(why)


def name(value):
    require(
        type(value) is str
        and 0 < len(value.encode()) <= 256
        and "\x00" not in value
        and value.strip() == value,
        "bounded opaque name",
    )
    return value


def number(x):
    require(
        type(x) in (int, float) and -1e100 <= x <= 1e100 and math.isfinite(x),
        "finite bounded number",
    )
    return float(x)


def integer(x):
    require(type(x) is int and 0 <= x <= MAX_SAFE_INT, "nonnegative wire-safe integer")
    return x


def keys(obj, expected):
    require(
        type(obj) is dict and obj.keys() == set(expected.split()), "unexpected schema"
    )


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def decode(raw, limit=MAX_BYTES):
    def unique(items):
        d = dict(items)
        require(len(d) == len(items), "duplicate key")
        return d

    require(type(raw) is bytes and 0 < len(raw) <= limit, "invalid packet length")

    def exact_int(token):
        i = int(token)
        require(abs(i) <= MAX_SAFE_INT, "unsafe JSON integer")
        return i

    return json.loads(raw.decode("utf8"), object_pairs_hook=unique, parse_int=exact_int)


def field(obj):
    """Freeze sparse triadic coordinates. Omitted labels stay unknown."""
    require(type(obj) is dict and obj.keys() <= INDEX.keys(), "HMCE labels required")
    result = []
    for label in sorted(obj, key=INDEX.get):
        weights = obj[label]
        require(type(weights) is list and len(weights) == 3, "three coordinates")
        w = tuple(map(number, weights))
        require(
            min(w) >= 0 and max(w) <= 1 and abs(sum(w) - 1) <= 1e-12, "invalid simplex"
        )
        result.append((INDEX[label], w))
    return tuple(result)


def level_field(obj, micro):
    """Ordinal HMCE levels are distinct from unsigned salience and probability."""
    require(type(obj) is dict and obj.keys() == {LABELS[i] for i, _ in micro},
            "levels must match the known microzones")
    levels = tuple((i, integer(obj[LABELS[i]])) for i, _ in micro)
    require(all(v < 64 for _, v in levels), "level outside 0..63")
    return levels


def as_micro(pairs):
    return Microfield.from_weights({LABELS[i]: w for i, w in pairs})


def as_dict(pairs):
    return {LABELS[i]: list(w) for i, w in pairs}


@dataclass(frozen=True)
class Orientation:
    predicate: str
    from_role: str
    identity: str
    to_role: str
    confidence: float

    @classmethod
    def parse(cls, row):
        keys(row, "predicate from_role identity to_role confidence")
        c = number(row["confidence"])
        require(0 <= c <= 1 and row["from_role"] != row["to_role"], "orientation")
        return cls(
            *(name(row[k]) for k in ("predicate", "from_role", "identity", "to_role")),
            c,
        )


@dataclass(frozen=True)
class Query:
    scope: str
    context: str
    time: int
    provenance: str
    cue64: tuple
    micro: tuple
    uncertain: bool
    orientations: tuple
    levels: tuple | None = None

    @classmethod
    def parse(cls, raw):
        o = decode(raw)
        require(type(o) is dict, "query object")
        spatial = o.get("version") == SPATIAL_QUERY
        keys(
            o,
            "version scope context time provenance cue64 micro uncertain orientations"
            + (" levels" if spatial else ""),
        )
        require(
            o["version"] in (QUERY, SPATIAL_QUERY) and type(o["uncertain"]) is bool,
            "query version/uncertainty",
        )
        v, rows = o["cue64"], o["orientations"]
        require(type(v) is list and len(v) == len(LABELS) == 64, "64D HMCE cue")
        v = tuple(map(number, v))
        require(max(map(abs, v)) <= 1, "cue outside [-1,1]")
        require(type(rows) is list and 1 <= len(rows) <= 2, "one or two orientations")
        paths = tuple(map(Orientation.parse, rows))
        micro = field(o["micro"])
        return cls(
            name(o["scope"]),
            name(o["context"]),
            integer(o["time"]),
            name(o["provenance"]),
            v,
            micro,
            o["uncertain"],
            paths,
            level_field(o["levels"], micro) if spatial else None,
        )

    def wire(self):
        return encode(
            {
                "version": QUERY if self.levels is None else SPATIAL_QUERY,
                **({} if self.levels is None else
                   {"levels": {LABELS[i]: v for i, v in self.levels}}),
                "scope": self.scope,
                "context": self.context,
                "time": self.time,
                "provenance": self.provenance,
                "cue64": self.cue64,
                "micro": as_dict(self.micro),
                "uncertain": self.uncertain,
                "orientations": [vars(x) for x in self.orientations],
            }
        )

    @property
    def hmce_gain64(self):
        """v1 is unsigned salience only. A signed VSA chart needs its own schema."""
        return tuple(map(abs, self.cue64))

    def rank(self, candidates):
        """Rank typed candidates by coverage then distance. Never assert identity."""
        source = as_micro(self.micro)
        weight = 1.0 + np.asarray(self.hmce_gain64)
        observed = weight[source.known].sum()
        scores = []
        for label, other in candidates.items():
            require(type(other) is Microfield, "typed candidate")
            overlap = source.known & other.known
            if overlap.any():
                mass = weight[overlap].sum()
                d = np.square(source.points[overlap] - other.points[overlap]).sum(1)
                scores.append(
                    (
                        name(label),
                        float(mass / observed),
                        float(weight[overlap] @ d / (3 * mass)),
                    )
                )
        return tuple(sorted(scores, key=lambda x: (-x[1], x[2], x[0])))


@dataclass(frozen=True)
class Observation:
    source: str
    revision: int
    group: str
    event: str
    scope: str
    context: str
    time: int
    predicate: str
    left: str
    right: str
    before: tuple
    after: tuple
    present: bool
    intervals: tuple
    before_levels: tuple | None = None
    after_levels: tuple | None = None
    partition: str | None = None

    @property
    def chart_key(self):
        return self.scope, self.context, self.time, self.predicate

    @classmethod
    def parse(cls, raw, parameters):
        o = decode(raw)
        require(type(o) is dict, "event object")
        spatial = o.get("version") == SPATIAL_EVENT
        keys(
            o,
            "version origin source revision group event scope context time predicate "
            "left right before after present intervals"
            + (" before_levels after_levels partition" if spatial else ""),
        )
        require(
            o["version"] in (EVENT, SPATIAL_EVENT) and o["origin"] == "external",
            "external witness required",
        )
        require(type(o["present"]) is bool, "explicit polarity")
        require(not spatial or o["partition"] in ("fit", "validate"), "bad partition")
        measures = o["intervals"]
        require(type(measures) is dict and len(measures) <= 16, "bounded intervals")
        intervals = []
        for k, item in sorted(measures.items()):
            keys(item, "unit low high")
            spec = parameters.get(k)
            lo, hi = item["low"], item["high"]
            require(
                spec is not None
                and item["unit"] == spec.unit
                and spec.accepts(lo)
                and spec.accepts(hi)
                and lo <= hi,
                "typed event interval",
            )
            intervals.append((k, spec.unit, spec.dtype, lo, hi))
        before, after = field(o["before"]), field(o["after"])
        require(
            o["present"] or not (before or after or intervals),
            "absent event has payload",
        )
        return cls(
            name(o["source"]),
            integer(o["revision"]),
            name(o["group"]),
            name(o["event"]),
            name(o["scope"]),
            name(o["context"]),
            integer(o["time"]),
            name(o["predicate"]),
            name(o["left"]),
            name(o["right"]),
            before,
            after,
            o["present"],
            tuple(intervals),
            level_field(o["before_levels"], before) if spatial else None,
            level_field(o["after_levels"], after) if spatial else None,
            o.get("partition"),
        )
