"""HKB-13. Select once on calibration, verify on unseen topics, never retry.

This opt-in constructor returns the same HKB-09 sensor interface. Both native
channels, the chosen action AND its independent policy check remain mandatory.
No default policy is modified.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np

from .contract import require
from .mesh_accumulation import AccumulatingMemory, _prefix_id
from .mesh_attention import MODES, _paired, _pin
from .mesh_error import ACTIONS, Decision, ErrorAttention, _qualify, _surprise

VERSION = "hkb.mesh.admission.v1"
TASKS = (*MODES, "effect")
COST = 0.025  # in error-ratio units per additional four blocks


@dataclass(frozen=True)
class Profile:
    action: str
    blocks: int
    # Raw ratios, None if a control or target is silent.
    comparisons: tuple
    verified: tuple

    def receipt(self):
        return _pin(
            [
                VERSION,
                self.action,
                self.blocks,
                self.comparisons,
                [s.receipt() for s in self.verified],
            ]
        )

    def overlaps(self, row):
        return any(
            s.source == row.source or s.group == row.group or s.prefix == row.prefix
            for s in self.verified
        )

    def decision(self, features):
        # The route is frozen. No per-query utility estimates are used.
        return Decision(self.action, _surprise(features), None, None)


def _ratio(gate):
    if gate.model is None or not gate.mean or not gate.control:
        return None
    return gate.model / min(gate.mean, gate.control)


def _cost(row):
    action, n, ratios = row
    worst = max(float("inf") if v is None else v for v in ratios)
    return (worst >= 0.95, worst + COST * (n - 8) / 4, n, ACTIONS.index(action))


def _select(reader, fit, cal, groups):
    """No verification data or opportunity to switch after a failed check."""
    short = copy(reader._model)
    short.routes = tuple(route[:12] for route in short.routes)
    short_gates, short_signs = _qualify(
        short,
        reader._reg,
        reader._threshold,
        fit,
        cal,
        reader._memory.channel("sustain").path,
        groups,
    )
    options = []
    for model, gates, signs in (
        (reader._model, reader._gates, reader._signs),
        (short, short_gates, short_signs),
    ):
        for action, route in zip(ACTIONS, model.routes, strict=True):
            if model is short and action == "stop":
                continue
            ratios = tuple(_ratio(gates[action, m]) for m in TASKS)
            options.append(((action, len(route), ratios), model, gates, signs))
    best = min(options, key=lambda o: _cost(o[0]))
    return best, tuple(o[0] for o in options)


def _verification(reader, rows):
    """Strictly paired witnesses, disjoint from fit/cal even after renaming."""
    require(
        type(rows) is tuple and len(rows) == 16, "eight verification pairs required"
    )
    memory = AccumulatingMemory(reader)
    prior = reader._memory.snapshot(
        reader._owner, MODES[0], reader._cut, expected=reader._generation
    )
    sources = {w.source for w in prior}
    groups = {w.group for w in prior}
    prefixes = {_prefix_id(w.array()[:2]) for w in prior}
    entries = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        s, _, _ = memory._measure(a, b, partition="verify")
        require(
            s.source not in sources
            and s.group not in groups
            and s.prefix not in prefixes,
            "verification overlap",
        )
        sources.add(s.source)
        prefixes.add(s.prefix)
        entries.append((s, np.stack((a.array(), b.array()))))
    entries.sort(key=lambda t: t[0].source)
    topics = [s.group for s, _ in entries]
    require(
        all(topics.count(g) == 2 for g in set(topics)),
        "two verification forms per topic",
    )
    return tuple(s for s, _ in entries), np.stack([z for _, z in entries])


def verified_reader(memory, owner, cut, verification, *, expected):
    """Build a new reader. A failed gate returns a refusing reader, never a fallback."""
    reader = ErrorAttention(memory, owner, cut, expected=expected)
    fit, cal = _paired(memory, owner, cut, expected)
    rows = memory.snapshot(owner, MODES[0], cut, expected=expected)
    groups = [w.group for w in rows if w.partition == "cal"]
    selected, comparisons = _select(reader, fit, cal, groups)
    (action, n, _), model, gates, signs = selected
    sources, panel = _verification(reader, verification)
    check, envelope = _qualify(
        model,
        reader._reg,
        reader._threshold,
        fit,
        panel,
        memory.channel("sustain").path,
        [s.group for s in sources],
    )
    # The policy always uses the same fixed route even when this test fails.
    # Action gates come from cal. Policy gates are for precisely that route
    # on the independent panel, not the old mixture's scores.
    reader._model = model
    reader._gates = {**gates, **{("policy", m): check[action, m] for m in TASKS}}
    reader._signs = {**signs, "policy": envelope[action]}
    reader._profile = Profile(action, n, comparisons, sources)
    reader._evidence = reader._derived_digest()
    require(reader.current(), "concurrent revision")
    return reader
