"""HMCE-64 v1. The two 8x8 inventories have different semantics and indexing."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from types import MappingProxyType

AXES = MappingProxyType(
    {
        "topology": (
            "core",
            "hub",
            "bridge",
            "path",
            "cluster",
            "leaf",
            "anomaly",
            "gap",
        ),
        "role": (
            "agent",
            "patient",
            "predicate",
            "instrument",
            "attribute",
            "locus",
            "cause",
            "goal",
        ),
        "mode": (
            "literal",
            "metaphor",
            "metonymy",
            "irony",
            "hyperbole",
            "symbol",
            "formal",
            "euphemism",
        ),
        "epistemic": (
            "axiom",
            "empirical",
            "consensus",
            "hypothesis",
            "opinion",
            "anecdote",
            "myth",
            "disinformation",
        ),
        "time": (
            "timeless",
            "archive",
            "genesis",
            "current",
            "trend",
            "cycle",
            "forecast",
            "obsolete",
        ),
        "origin": (
            "sensory",
            "inference",
            "intuition",
            "testimony",
            "authority",
            "tradition",
            "experiment",
            "postulate",
        ),
        "scale": (
            "micro",
            "component",
            "system",
            "network",
            "global",
            "meta",
            "isomorphism",
            "cosmic",
        ),
        "use": (
            "declarative",
            "procedural",
            "normative",
            "evaluative",
            "warning",
            "heuristic",
            "generative",
            "phatic",
        ),
    }
)
LABELS = tuple(label for group in AXES.values() for label in group)
INDEX = MappingProxyType({label: i for i, label in enumerate(LABELS)})

# Named property types belong to the separate A inventory.
BLOCKS = MappingProxyType(
    {
        "structure": MappingProxyType(
            {
                "node": "reference",
                "abstraction": "unit",
                "hierarchy": "reference",
                "centrality": "unit",
                "direction": "reference",
                "strength": "unit",
                "domain": "set",
                "part": "reference",
            }
        ),
        "event": MappingProxyType(
            {
                "agent": "reference",
                "predicate": "reference",
                "patient": "reference",
                "instrument": "reference",
                "attribute": "reference",
                "causal_role": "reference",
                "locus": "reference",
                "beneficiary": "reference",
            }
        ),
        "semiotics": MappingProxyType(
            {
                "literalness": "unit",
                "trope": "set",
                "compression": "unit",
                "modality": "set",
                "register": "reference",
                "polysemy": "unit",
                "presupposition": "reference",
                "explicitness": "unit",
            }
        ),
        "evidence": MappingProxyType(
            {
                "confidence": "unit",
                "truth": "reference",
                "origin": "set",
                "falsifiability": "unit",
                "consensus": "reference",
                "half_life": "measure",
                "contradiction": "unit",
                "completeness": "unit",
            }
        ),
        "dynamics": MappingProxyType(
            {
                "time": "reference",
                "duration": "measure",
                "frequency": "measure",
                "aspect": "reference",
                "reversible": "boolean",
                "rate": "measure",
                "order": "reference",
                "age": "measure",
            }
        ),
        "logic": MappingProxyType(
            {
                "quantifier": "reference",
                "polarity": "reference",
                "modality_logic": "reference",
                "fuzziness": "unit",
                "measure": "measure",
                "precision": "measure",
                "comparison": "reference",
                "deontic": "reference",
            }
        ),
        "value": MappingProxyType(
            {
                "valence": "signed",
                "arousal": "unit",
                "utility": "unit",
                "priority": "unit",
                "risk": "unit",
                "intent": "reference",
                "ethics": "signed",
                "novelty": "unit",
            }
        ),
        "context": MappingProxyType(
            {
                "culture": "set",
                "environment": "set",
                "access": "reference",
                "complexity": "unit",
                "executable": "boolean",
                "reflexivity": "unit",
                "sensitivity": "unit",
                "revision": "revision",
            }
        ),
    }
)
KINDS = MappingProxyType(
    {key: kind for block in BLOCKS.values() for key, kind in block.items()}
)
REVIEW = frozenset(("gap", "anomaly", "disinformation"))


def _number(value, low=-1e100, high=1e100):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not low <= value <= high
        or not isfinite(value)
    ):
        raise ValueError("finite bounded number required")
    return float(value)


def _ref(x):
    if type(x) is not str or not x.strip() or len(x) > 256:
        raise ValueError("bounded nonempty opaque reference required")
    return x


@dataclass(frozen=True)
class Measure:
    value: float
    unit: str
    tolerance: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "value", _number(self.value))
        _ref(self.unit)
        object.__setattr__(self, "tolerance", _number(self.tolerance, 0))


@dataclass(frozen=True)
class Revision:
    number: int
    previous: str | None = None

    def __post_init__(self):
        if type(self.number) is not int or not 0 <= self.number < 2**63:
            raise ValueError("nonnegative revision required")
        if self.previous is not None:
            _ref(self.previous)


def _field(key, value):
    kind = KINDS.get(key)
    if kind == "unit":
        return _number(value, 0, 1)
    if kind == "signed":
        return _number(value, -1, 1)
    if kind == "reference":
        return _ref(value)
    if (
        kind == "set"
        and type(value) in (set, frozenset, tuple, list)
        and 1 <= len(value) <= 64
    ):
        return frozenset(_ref(v) for v in value)
    if type(value) is {"boolean": bool, "measure": Measure, "revision": Revision}.get(
        kind
    ):
        return value
    raise ValueError(f"unknown or incorrectly typed property {key!r}")


def agreement(key, a, b):
    """Inputs come from validated profiles. A different unit never implies proximity."""
    kind = KINDS[key]
    if kind in ("unit", "signed"):
        return 1 - abs(a - b) / (2 if kind == "signed" else 1)
    if kind == "set":
        return len(a & b) / len(a | b)
    if kind == "measure":
        return float(
            a.unit == b.unit and abs(a.value - b.value) <= a.tolerance + b.tolerance
        )
    return float(a == b)


@dataclass(frozen=True, init=False)
class Profile:
    """Sparse independent category strengths and typed state. Omission is unknown."""

    categories: tuple
    fields: tuple

    def __init__(self, categories=None, **fields):
        labels = {} if categories is None else dict(categories)
        if not labels.keys() <= INDEX.keys():
            raise ValueError("unknown HMCE category")
        object.__setattr__(
            self,
            "categories",
            tuple((k, _number(labels[k], 0, 1)) for k in sorted(labels, key=INDEX.get)),
        )
        object.__setattr__(
            self, "fields", tuple(sorted((k, _field(k, v)) for k, v in fields.items()))
        )

    def revise(self, categories=None, **fields):
        """Replace only named coordinates. None clears a coordinate to unknown."""
        tags = dict(self.categories) | ({} if categories is None else dict(categories))
        props = dict(self.fields) | fields
        if not tags.keys() <= INDEX.keys() or not props.keys() <= KINDS.keys():
            raise ValueError("unknown coordinate")
        return Profile(
            {k: v for k, v in tags.items() if v is not None},
            **{k: v for k, v in props.items() if v is not None},
        )

    @property
    def support(self):
        fields = dict(self.fields)
        return fields.get("confidence", 0.0) * fields.get("completeness", 1.0)

    @property
    def gain(self):
        """Local fit weight, never a truth probability or a native write grant."""
        tags, fields = dict(self.categories), dict(self.fields)
        risk = max(
            fields.get("contradiction", 0.0),
            *(tags.get(k, 0.0) for k in REVIEW),
        )
        return self.support * (1 - risk)
