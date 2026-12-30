"""Current UKC source bindings for discovery, with episode-local invalidation."""

from __future__ import annotations

from dataclasses import dataclass

from .discovery import MAX_STEPS, MAX_TRACES, Trace
from .evolution import EvolvingGraph


@dataclass(frozen=True)
class _Window:
    events: tuple
    pins: tuple
    calibration: bool
    selection: bool


class SpaceStream:
    """Ordered observations from one HMCE scope and role. Refit after evidence changes."""

    def __init__(self, memory, scope, role):
        if role not in memory.owner.roles:
            raise ValueError("unregistered role")
        self.memory = memory
        self.scope = scope
        self.role = role
        self._windows = ()
        self._cached = None

    def _notes(self, events):
        return tuple(self.memory.current(self.scope, o, self.role) for o in events)

    def _build(self, windows):
        notes = tuple(self._notes(w.events) for w in windows)
        if self._cached is not None and self._cached[0] == notes:
            return self._cached[1:]
        train, cal, review, stale = [], [], [], []
        groups = set()
        for window, rows in zip(windows, notes, strict=True):
            if any(
                note is None or note.source != pin or note.code.profile.gain <= 0
                for note, pin in zip(rows, window.pins, strict=True)
            ):
                # Dropping just the missing tick would invent a transition.
                stale.append(window.events)
                continue
            witnesses = {r[0] for n in rows for r in n.source[2]}
            if witnesses & groups:
                raise ValueError("shared UKC provenance between windows")
            groups.update(witnesses)
            trace = Trace(
                window.events[0],
                tuple(n.code.x for n in rows),
                min(n.code.profile.gain for n in rows),
            )
            dest = review if window.selection else cal if window.calibration else train
            dest.append(trace)
        graph = EvolvingGraph(tuple(train), tuple(cal), tuple(review))
        if graph.concepts:
            origins, signals = graph._law_sources
            graph._law_sources = origins.union(groups), signals
        self._cached = notes, graph, tuple(stale)
        return graph, tuple(stale)

    def observe(self, events, *, calibration=False, selection=False):
        self.extend((events,), calibration=calibration, selection=selection)

    def extend(self, batch, *, calibration=False, selection=False):
        """Install the whole batch or leave the previous model available."""
        if (
            type(batch) is not tuple
            or not batch
            or len(batch) + len(self._windows) > MAX_TRACES
            or type(calibration) is not bool
            or type(selection) is not bool
            or (calibration and selection)
        ):
            raise ValueError("bounded batch required")
        windows = list(self._windows)
        for events in batch:
            if (
                type(events) is not tuple
                or not 1 <= len(events) <= MAX_STEPS
                or any(type(o) is not str for o in events)
                or len(set(events)) != len(events)
            ):
                raise ValueError("ordered distinct occurrences required")
            rows = self._notes(events)
            if any(n is None or n.code.profile.gain <= 0 for n in rows):
                raise ValueError("current qualified observations required")
            windows.append(
                _Window(events, tuple(n.source for n in rows), calibration, selection)
            )
        self._build(windows)
        self._windows = tuple(windows)

    @property
    def diagnostics(self):
        graph, stale = self._build(self._windows)
        book = graph.initial
        return {
            "windows": len(self._windows),
            "stale": len(stale),
            "initial_spaces": len(book.spaces),
            "current_spaces": len(graph.book.spaces),
            "revision_limit": graph.limited,
            "donor_limit": graph.donor_limit,
            "transfer_rejections": dict(graph.rejected),
            "limited": book.limited,
            "neighborhood": book.neighborhood,
            "unconfirmed": book.provisional,
            "evicted": book.evicted,
            "ambiguous": book.ambiguous,
            "saturated": book.saturated,
            "repeated": book.repeated,
        }

    @property
    def stale(self):
        return self._build(self._windows)[1]

    @property
    def spaces(self):
        return self._build(self._windows)[0].book.spaces

    @property
    def links(self):
        return self._build(self._windows)[0].links

    @property
    def trials(self):
        return self._build(self._windows)[0].trials

    @property
    def concepts(self):
        return self._build(self._windows)[0].concepts

    @property
    def rotation_classes(self):
        return self._build(self._windows)[0].rotation_classes

    @property
    def transfers(self):
        return self._build(self._windows)[0].transfers

    def law_space(self, steps=4):
        """Return a live view. A superseded donor snapshot invalidates derived operators."""
        from .laws import LawHierarchy

        def current():
            return self._build(self._windows)[0]

        return LawHierarchy(current(), steps, _current=current)

    def locate(self, signal):
        return self._build(self._windows)[0].locate(signal)

    def predict(self, signal, steps=1):
        return self._build(self._windows)[0].predict(signal, steps)

    def query_next(self, cues, signal, *, steps=1, hints=None):
        """Use a forecast only to rank an otherwise ambiguous UKC read."""
        from .memory import Route

        cues = tuple(cues)
        answer = self.memory.owner.query(self.scope, cues, self.role)
        if answer.status != "ambiguous":
            return Route(answer, answer.status)
        prediction = self.predict(signal, steps)
        if prediction.vector is None:
            return Route(answer, "forecast_" + prediction.status)
        return self.memory.query(self.scope, cues, self.role, prediction.vector, hints)
