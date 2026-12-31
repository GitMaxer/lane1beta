"""Sparse factual and predictive lanes for HKB-02 and HKB-04. No write permission."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from hashlib import sha256

from .alternatives import VERSION, _parse
from .body import Frame
from .contract import INDEX, LABELS, Query, decode, encode, require
from .lattice import Field

JOINT = "hkb.joint.v1"


@dataclass(frozen=True)
class Facts:
    evidence: Frame
    levels: tuple
    micro_mask: int
    level_mask: int
    conflict_mask: int
    insufficient_mask: int
    paired: Field

    @property
    def unknown_mask(self):
        return ((1 << 64) - 1) & ~(
            self.micro_mask | self.conflict_mask | self.insufficient_mask
        )


def factual(body, query):
    """Preserve exact evidence including partially supported or contradictory fields.

    Only jointly attested level + triangle pairs can enter the distributed state.
    No spatial rule is trained by this read.
    """
    frame = body.read(query.wire())
    if frame.status != "observed" or len(query.orientations) != 1:
        return Facts(frame, (), 0, 0, 0, 0, Field(()))
    o = query.orientations[0]
    reverse = o.from_role == body.roles[o.predicate][1]
    levels = defaultdict(lambda: defaultdict(set))
    for sid, *_ in frame.pins:
        _, row = body._active[sid]
        for i, level in (row.before_levels if reverse else row.after_levels) or ():
            levels[i][level].add(row.group)
    known = ordinal = conflict = insufficient = 0
    pairs, observed = [], []
    for label, status, weights, _ in frame.facets:
        i = INDEX[label]
        bit = 1 << i
        if status == "observed":
            known |= bit
        elif status == "conflict":
            conflict |= bit
        else:
            insufficient |= bit
        choices = levels[i]
        if not choices:
            continue
        value, groups = next(iter(choices.items()))
        if len(choices) > 1:
            state = "conflict"
            conflict |= bit
        elif len(groups) < body._minimum:
            state = "insufficient_evidence"
            insufficient |= bit
        else:
            state = "observed"
            ordinal |= bit
            if status == "observed":
                pairs.append((i, value, weights))
        observed.append((LABELS[i], state, value if state == "observed" else None))
    return Facts(
        frame,
        tuple(observed),
        known,
        ordinal,
        conflict,
        insufficient,
        Field(tuple(pairs)),
    )


@dataclass(frozen=True)
class Joint:
    """One or two unflattened cues, one factual lane and only aggregate predictions."""

    packet_sha: str
    cues: tuple
    facts: Facts
    prediction_status: str
    inferred: tuple
    inferred_mask: int
    inferred_level_mask: int
    prediction_pins: tuple
    skipped: tuple
    version: str = JOINT
    execution_permitted: bool = field(default=False,init=False)

    def wire(self):
        return encode(
            asdict(self)
            | {
                "execution_permitted": False,
                "unknown_micro_mask": hex(self.facts.unknown_mask),
                "facts": asdict(self.facts)
                | {
                    k: hex(v)
                    for k, v in vars(self.facts).items()
                    if k.endswith("_mask")
                },
                "inferred_mask": hex(self.inferred_mask),
                "inferred_level_mask": hex(self.inferred_level_mask),
            }
        )


def joint_read(body, packet):
    """Consume v2 or correlated alternatives without changing the existing readout()."""
    raw = decode(packet)
    require(type(raw) is dict, "query object")
    if raw.get("version") == VERSION:
        choices = _parse(packet)
        read = body.spatial_alternatives(packet)
        inputs = [
            (key, mass, dep, Query.parse(wire))
            for key, (mass, dep, wire) in sorted(choices.items())
        ]
        pins = read.branches[0].read.pins
        skipped = tuple((b.identity, b.read.skipped) for b in read.branches) + (
            ("aggregate", read.skipped),
        )
    else:
        query = Query.parse(packet)
        inputs = [("single", 1.0, "v2", query)]
        read = body.spatial(packet)
        pins = read.pins
        skipped = (("single", read.skipped),)
    # An ambiguous grounded route cannot choose a factual target, even on a tie.
    query = inputs[0][-1]
    require(len(query.orientations) == 1, "one grounded route per joint frame")
    facts = factual(body, query)
    cues = tuple(
        (k, m, d, decode(q.wire()), hex(Field.from_query(q).mask))
        for k, m, d, q in inputs
    )
    return Joint(
        sha256(packet).hexdigest(),
        cues,
        facts,
        read.status,
        read.predictions,
        sum(1 << INDEX[r.facet] for r in read.predictions),
        sum(1 << INDEX[r.facet] for r in read.predictions if r.level is not None),
        pins,
        skipped,
    )


def joint_current(body, packet, prior):
    return type(prior) is Joint and prior == joint_read(body, packet)
