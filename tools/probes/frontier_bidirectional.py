"""03.3.3. Two-way access to one transient, two-role event table.

The direction comes from whichever varying slot the question addresses.
Only contrasts of complete clauses are delivered to the decoder.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from tools.probes.frontier_factor import average, contrast, tangent
from tools.probes.frontier_role_index_contract import blend, trace, unit
from tools.probes.frontier_sparse_events import Event, SparseEvents, normalized, split_frame

ROLES = ("left", "right")
ARMS = ("stock", "query", "dual", "flipped")


@dataclass(frozen=True)
class Scene:
    bank: SparseEvents
    grid: tuple

    def select(self, cues):
        hits = set()
        for cue in cues:
            for role in ROLES:
                m = self.bank.match("here", "relate", {role: cue}, floor=.80)
                if m.event is not None:
                    hits.add((role, int(m.event.key)))
                elif m.status == "ambiguous":
                    return None, "ambiguous"
        if len(hits) != 1:
            return None, "multiple" if hits else "missing"
        return next(iter(hits)), "addressed"

    def read(self, source, row):
        if source not in ROLES or row not in (0, 1):
            raise ValueError("invalid address")
        other = 1-row
        by_left = tuple(average(*r) for r in self.grid)
        by_right = tuple(average(*r) for r in zip(*self.grid, strict=True))
        left = contrast(by_left[row], by_left[other])
        right = contrast(by_right[row], by_right[other])
        mixed = contrast(self.grid[row][row], self.grid[other][other])
        error = math.dist(mixed, tuple(x+y for x, y in zip(left, right, strict=True)))
        if error > 1e-10:
            raise ValueError("mixed direction did not reconstruct")
        return (right if source == "left" else left), mixed, error


def compile_scene(parts, encode):
    """Two rows of actual assertions. Off-diagonals are temporary controls."""
    words = [clause.split() for _, clause in parts]
    a, b = [j for j, (x, y) in enumerate(zip(*words, strict=True))
            if x.casefold() != y.casefold()]
    codes, events, grid = {}, [], []
    for i, sentence in enumerate(words):
        links = tuple((role, role+str(i)) for role in ROLES)
        for (_, code), j in zip(links, (a, b), strict=True):
            codes[code] = trace(encode(sentence[j]))
        events.append(Event("here", str(i), "relate", links))
        row = []
        for template in words:
            clone = template.copy()
            clone[a] = sentence[a]
            row.append(normalized(trace(encode(" ".join(clone)))))
        grid.append(tuple(row))
    return Scene(SparseEvents(codes, events), tuple(grid))


def apply(base, prompt, arm, encode):
    """No label, task, expected direction, logits or runtime adaptation."""
    if arm not in ARMS:
        raise ValueError("unrecognized intervention")
    if arm == "stock":
        return blend(base, ()), {"status": "stock"}
    frame = split_frame(prompt)
    if frame is None:
        return blend(base, ()), {"status": "unsupported"}
    parts, question = frame
    q = trace(encode(question))
    if arm == "query":
        return blend(base, (q,)), {"status": "query"}
    scene = compile_scene(parts, encode)
    hit, status = scene.select(trace(encode(w)) for w in question[:-1].split())
    if hit is None:
        return blend(base, (q,)), {"status": status}
    source, row = hit
    payload, mixed, error = scene.read(source, row)
    u = unit(base)
    direction = tangent(payload, u)
    norm, budget = math.hypot(*direction), math.hypot(*tangent(mixed, u))
    info = dict(status=status, source=source, row=row, reconstruction=error,
                projected=norm, budget=budget)
    if norm <= .02 or budget <= 1e-12:
        return blend(base, (q,)), dict(info, status="weak", delivered=0.)
    scale = (1 if arm == "dual" else -1)*budget/norm
    term = tuple(scale*x for x in direction)
    return blend(base, (q, term)), dict(info, delivered=math.hypot(*term))
