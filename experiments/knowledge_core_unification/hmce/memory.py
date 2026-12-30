"""Role- and occurrence-local annotations over one current UKC source ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .geometry import Classifier, Code, Match
from .schema import Profile

if TYPE_CHECKING:
    from knowledge_core import Answer, KnowledgeCore


@dataclass(frozen=True)
class Annotation:
    revision: int
    source: tuple
    code: Code


@dataclass(frozen=True)
class Candidate:
    occurrence: str
    identity: str
    similarity: Match


@dataclass(frozen=True)
class Route:
    answer: Answer
    status: str
    candidates: tuple[Candidate, ...] = ()
    question: str | None = None

    @property
    def hypothesis(self):
        return self.candidates[0].identity if self.status == "hypothesis" else None


def _question(profiles, hints):
    """Choose the unused coordinate separating most remaining occurrence pairs."""
    best, count = None, 0
    for prefix, attr in (("category", "categories"), ("field", "fields")):
        maps = [dict(getattr(p, attr)) for p in profiles]
        keys = (
            set.intersection(*(set(m) for m in maps))
            - dict(getattr(hints, attr)).keys()
        )
        for k in sorted(keys):
            # Avoid asking for opaque IDs and private implementation metadata.
            if prefix == "field" and k not in (
                "domain",
                "environment",
                "time",
                "polarity",
                "modality",
                "part",
                "register",
                "intent",
            ):
                continue
            values = [m[k] for m in maps]
            if prefix == "category":
                if any(v == 0.5 for v in values):
                    continue
                values = [v > 0.5 for v in values]
            groups = {}
            for v in values:
                groups[v] = groups.get(v, 0) + 1
            splits = len(values) ** 2 - sum(n * n for n in groups.values())
            if splits > count:
                count, best = splits, f"{prefix}.{k}"
    return best


class HMCE:
    """Single-writer derived index. Classification cannot issue or change a UKC answer."""

    def __init__(self, owner: KnowledgeCore):
        self.owner = owner
        self._banks = {}
        self._models = {}
        self._negatives = {}

    def open_spaces(self, scope, role):
        """Start unsupervised discovery from ordered, source-qualified occurrences."""
        from .stream import SpaceStream

        return SpaceStream(self, scope, role)

    def _row(self, scope, occurrence, role):
        if role not in self.owner.roles:
            raise ValueError("unregistered role")
        epoch, _, variants, authorized, _ = self.owner._scope(scope)
        current = authorized.get(occurrence)
        if current is None or current[1] != 1:
            return None
        # A negation may live under another occurrence ID. Quarantine identical
        # bindings even when the negative row itself lacks a second witness.
        cache = self._negatives.get(scope)
        if cache is None or cache[0] != epoch:
            denied = {b for vs in variants.values() for b, p, _ in vs if p < 0}
            self._negatives[scope] = epoch, denied
        return None if current[0] in self._negatives[scope][1] else current

    def annotate(
        self,
        scope,
        occurrence,
        role,
        profile,
        *,
        expected=-1,
        signal=None,
        bindings=None,
    ):
        """Attach external supervision to the *current* positive row, by revision."""
        source = self._row(scope, occurrence, role)
        if source is None:
            raise ValueError("current independent positive UKC row required")
        key = scope, role
        old = self._banks.get(key, {}).get(occurrence)
        if type(expected) is not int or expected != (old.revision if old else -1):
            raise ValueError("annotation revision mismatch")
        if signal is None:
            signal = self.owner.anchors.code(dict(source[0])[role])
        # Optional type -> UKC role bindings are resolved from this same row.
        # Never populate an input fibre from the answer slot.
        directions = {}
        for label, slot in (bindings or {}).items():
            if slot not in self.owner.roles or slot == role:
                raise ValueError("only non-target UKC roles can bind a fibre")
            directions[label] = self.owner.anchors.code(dict(source[0])[slot])
        note = Annotation(expected + 1, source, Code(signal, profile, directions))
        self._banks.setdefault(key, {})[occurrence] = note
        self._models.pop(key, None)
        return note

    def revise(self, scope, occurrence, role, *, expected, categories=None, **fields):
        """Update selected coordinates, keeping the input signal and other bindings."""
        note = self.current(scope, occurrence, role)
        if note is None or type(expected) is not int or expected != note.revision:
            raise ValueError("missing or stale annotation")
        old = note.code
        p = old.profile.revise(categories, **fields)
        active = dict(p.categories)
        directions = {k: v for k, v in old.directions.items() if k in active}
        updated = Annotation(expected + 1, note.source, Code(old.x, p, directions))
        self._banks[scope, role][occurrence] = updated
        self._models.pop((scope, role), None)
        return updated

    def current(self, scope, occurrence, role):
        note = self._banks.get((scope, role), {}).get(occurrence)
        if note is not None and note.source == self._row(scope, occurrence, role):
            return note
        return None

    def classify(self, scope, role, signal):
        """Refit lazily on current observations only, never on a query."""
        if role not in self.owner.roles:
            raise ValueError("unregistered role")
        key = scope, role
        bank = self._banks.get(key)
        if not bank:
            return Classifier(()).predict(signal)
        epoch = self.owner.epochs[scope]
        cached = self._models.get(key)
        if cached is None or cached[0] != epoch:
            current = (self.current(scope, o, role) for o in sorted(bank))
            model = Classifier(note.code for note in current if note is not None)
            self._models[key] = epoch, model
        return self._models[key][1].predict(signal)

    def query(
        self, scope, cues, role, signal, hints=None, *, estimate=None, directions=None
    ):
        """Offer a detached hypothesis only when UKC has explicitly reported ambiguity."""
        answer = self.owner.query(scope, cues, role)
        if answer.status != "ambiguous":
            return Route(answer, answer.status)
        notes = [self.current(scope, o, role) for o in answer.occurrences]
        if any(n is None for n in notes):
            return Route(answer, "incomplete_profiles")
        if any(n.code.profile.gain == 0 for n in notes):
            return Route(answer, "review_evidence")
        if hints is None:
            hints = Profile()
        if estimate is None:
            estimate = self.classify(scope, role, signal)
        if type(estimate) is not Profile or estimate.fields:
            raise ValueError("estimates contain only category strengths")
        # A prediction may be questioned. Observations always supersede predictions.
        merged = Profile(
            dict(estimate.categories) | dict(hints.categories), **dict(hints.fields)
        )
        query = Code(signal, merged, directions or {})
        candidates = []
        for o, note in zip(answer.occurrences, notes, strict=True):
            identity = dict(note.source[0])[role]
            candidates.append(Candidate(o, identity, query.match(note.code)))
        candidates.sort(key=lambda c: (-c.similarity.score, c.occurrence))
        first = candidates[0]
        other = next(c for c in candidates if c.identity != first.identity)
        if (
            first.similarity.score <= 0
            or first.similarity.score - other.similarity.score < 0.05
        ):
            by_id = dict(zip(answer.occurrences, notes, strict=True))
            close = [
                by_id[c.occurrence].code.profile
                for c in candidates
                if first.similarity.score - c.similarity.score < 0.05
            ]
            ask = _question(
                close if len(close) > 1 else [n.code.profile for n in notes], hints
            )
            return Route(answer, "clarify", tuple(candidates), ask)
        return Route(answer, "hypothesis", tuple(candidates))
