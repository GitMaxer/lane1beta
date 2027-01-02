"""Versioned chart descriptors and sparse coordinate attachments."""
from dataclasses import dataclass, asdict
from math import isfinite, hypot
from .core import _names


@dataclass(frozen=True)
class Axis:
    name: str
    version: str
    geometry: str
    unit: str
    width: int = 1
    scale: float = 1.
    period: tuple = ()
    role: str = "object"

    def __post_init__(self):
        _names(self.name, self.version, self.unit)
        if self.geometry not in ("line", "ball", "sphere", "circle", "torus"):
            raise ValueError("unknown geometry")
        if type(self.width) is not int or self.width < 1 or self.role not in (
                "object", "relation", "context"):
            raise ValueError("invalid width or native role")
        if self.geometry == "circle" and self.width != 1:
            raise ValueError("circle width")
        cyclic = self.geometry in ("circle", "torus")
        if type(self.period) is not tuple or len(self.period) != (self.width if cyclic else 0):
            raise ValueError("one period per circular dimension")
        if not all(isfinite(x) and x > 0 for x in (self.scale, *self.period)):
            raise ValueError("positive scales required")

    def values(self, x):
        v = tuple(float(i) for i in x)
        if len(v) != self.width or not all(map(isfinite, v)):
            raise ValueError("invalid coordinates")
        if self.geometry == "ball" and hypot(*v) >= 1:
            raise ValueError("outside Poincare ball")
        if self.geometry == "sphere" and not hypot(*v):
            raise ValueError("zero direction")
        return v

    def attach(self, builder, subject, values, *, evidence=(), sources=()):
        if not evidence and not sources:
            raise ValueError("coordinates require provenance")
        slots = [("at", subject)] + [("uses", k) for k in evidence]
        return builder.bind("coordinate", slots, [asdict(self), self.values(values)], sources)
