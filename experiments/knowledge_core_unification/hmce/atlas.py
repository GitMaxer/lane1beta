"""Read-through acquisition from Wave 5 TypedKnowledgeView, with no second ledger."""

from __future__ import annotations

from .memory import HMCE
from .schema import AXES, KINDS, Measure, Profile

PARAMETERS = tuple(
    k for k, kind in KINDS.items() if kind in ("unit", "signed", "measure")
)


def _profile(view):
    if (
        view.status != "observed_with_typed_view"
        or len(view.ukc_answer.occurrences) != 1
    ):
        raise ValueError("one current typed UKC occurrence required")
    labels, fields = {}, {}
    for axis, state in view.categories:
        if state.status == "conflict":
            raise ValueError("conflicting category evidence")
        for item in state.labels:
            if item.label not in AXES[axis]:
                raise ValueError("unknown label in a mapped HMCE axis")
            labels[item.label] = {"observed": 1.0, "explicit_absence": 0.0}[item.status]
    for key, state in view.parameters:
        if state.status in ("unknown", "unknown_schema"):
            continue
        if state.status != "observed":
            raise ValueError("conflicting parameter evidence")
        low, high = state.compatible_interval
        if KINDS[key] == "measure":
            if state.dtype == "int64" and max(abs(low), abs(high)) > 2**53:
                raise ValueError("integer would lose precision")
            fields[key] = Measure((low + high) / 2, state.unit, (high - low) / 2)
        elif low == high and state.unit == "1":
            fields[key] = low
        else:
            raise ValueError("exact dimensionless scalar required")
    return Profile(labels, **fields)


class AtlasRouter:
    """Resolve complete training cues afresh for each read. Never persist an old view."""

    def __init__(self, bridge, scope, role, examples):
        from typed_view import TypedKnowledgeView

        if type(bridge) is not TypedKnowledgeView:
            raise TypeError("Wave 5 TypedKnowledgeView required")
        if (
            type(examples) is not tuple
            or not 1 <= len(examples) <= bridge.cap
            or any(
                type(cues) is not tuple or not 1 <= len(cues) < len(bridge.core.roles)
                for cues in examples
            )
        ):
            raise ValueError("bounded per-occurrence training cues required")
        self.bridge, self.scope, self.role, self.examples = (
            bridge,
            scope,
            role,
            examples,
        )

    def _read(self):
        memory = HMCE(self.bridge.core)
        seen = set()
        for cues in self.examples:
            view = self.bridge.query(
                self.scope,
                cues,
                self.role,
                categories=tuple(AXES),
                parameters=PARAMETERS,
            )
            profile = _profile(view)
            identity = view.ukc_answer.identity
            if identity in seen:
                raise ValueError("duplicate training identity")
            seen.add(identity)
            memory.annotate(
                self.scope, view.ukc_answer.occurrences[0], self.role, profile
            )
        return memory

    def classify(self, signal):
        return self._read().classify(self.scope, self.role, signal)

    def query(self, cues, signal, hints=None):
        return self._read().query(self.scope, cues, self.role, signal, hints)
