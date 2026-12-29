"""Research memory outside Flat. Bind context, person, color and object over time.

The first two axes identify a record. Activation requires two independent
observation IDs. A contradiction quarantines its key for this snapshot.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tools.probes.frontier_initiation import Plan
from tools.probes.frontier_role_index_contract import trace
from tools.probes.frontier_role_space import ROLES, RoleTensor, frozen, residual, route, rows


@dataclass(frozen=True, eq=False)
class Snapshot:
    memory: RoleTensor
    counts: tuple
    pending: int
    conflicts: int


def consolidate(observations):
    """Complete-link grouping on a small bounded batch. No chaining of near duplicates."""
    records = list(observations)
    if not 2 <= len(records) <= 256:
        raise ValueError("invalid batch")
    ids = set()
    groups = []
    for key, frame in records:
        if not isinstance(key, str) or not key or key in ids:
            raise ValueError("duplicate or invalid receipt")
        ids.add(key)
        frame = rows(frame)
        if frame.shape != (4, 64):
            raise ValueError("need four factors per record")
        candidates = []
        for g in groups:
            similar = (np.einsum("erd,rd->er", np.asarray(g)[:, :2], frame[:2]) >= .95).all(axis=1)
            if similar.any() and not similar.all():
                raise ValueError("non-transitive key match")
            if similar.all():
                candidates.append(g)
        if len(candidates) > 1:
            raise ValueError("overlapping context keys")
        if candidates:
            candidates[0].append(frame)
        else:
            groups.append([frame])
    committed, counts = [], []
    pending = conflicts = 0
    for g in groups:
        if len(g) < 2:
            pending += 1
        elif np.min(np.einsum("erd,frd->efr", g, g)) < .95:
            conflicts += 1
        else:
            committed.append(rows(np.mean(g, axis=0)))
            counts.append(len(g))
    if len(committed) < 2:
        raise ValueError("insufficient confirmed records")
    return Snapshot(RoleTensor(committed), tuple(counts), pending, conflicts)


# Each demonstration assigns a continuous 2-position × 3-source read.
# Sources are requested role, original cue and a neutral direction.
# These are explicit instruction priors. No native instruction learning is assumed.
DEMOS = ("Which goes with", "Stay silent about the for", "Give the and then repeat")
PROGRAMS = frozen(np.eye(3)[np.array([[0, 2], [2, 2], [0, 1]])])
ARMS = ("stock", "content", "bound", "exchange", "rotate")


@dataclass(frozen=True, eq=False)
class Binding:
    snapshot: Snapshot
    names: np.ndarray
    prototypes: np.ndarray
    pause: np.ndarray

    @classmethod
    def from_inputs(cls, snapshot, vocabulary, encode):
        codes = [trace(encode(w)) for w in vocabulary]
        pause = rows(residual(trace(encode("pause")), codes))
        return cls(snapshot, frozen([trace(encode(r)) for r in ROLES]),
                   frozen([command(s.split(), encode) for s in DEMOS]), frozen(pause))

    def schedule(self, tokens, encode, arm):
        scores = self.prototypes @ command(tokens, encode)
        i = int(np.argmax(scores))
        if scores[i] < .55 or scores[i]-np.delete(scores, i).max() < .08:
            return None
        w = np.exp(12*(scores-scores[i]))
        w /= w.sum()
        if arm == "rotate":
            w = np.roll(w, 1)
        if arm == "content":
            w = np.array([1., 0., 0.])
        return w


def command(tokens, encode):
    if not tokens:
        raise ValueError("no instruction")
    return rows(np.mean([trace(encode(t)) for t in tokens], axis=0))


def echo(base, prompt, encode, pause):
    """Read the input of an isolated imitation lesson at the two decoder positions."""
    parts = prompt.rstrip(".").split()
    if not parts or parts[0] != "Echo" or not (len(parts) == 2 or len(parts) == 4 and parts[2] == "then"):
        return Plan(base, base, dict(status="unsupported"))
    v = trace(encode(parts[1]))
    u = pause if len(parts) == 2 else trace(encode(parts[3]))
    norm = math.hypot(*base)
    return Plan(tuple((norm*np.asarray(v)).tolist()), tuple((norm*np.asarray(u)).tolist()),
                dict(status="echo", inputs=len(parts)//2))


def plan(base, prompt, arm, encode, binding):
    if arm not in ARMS:
        raise ValueError("unknown arm")

    def skip(status):
        return Plan(base, base, {"status": status})

    if arm == "stock":
        return skip("stock")
    if prompt.startswith("Echo "):
        return echo(base, prompt, encode, binding.pause)
    context, sep, q = prompt.partition(". ")
    if not sep or len(context.split()) != 1 or not q.endswith("?"):
        return skip("unsupported")
    try:
        table = binding.snapshot.memory
        tokens = q[:-1].split()
        parts = rows([trace(encode(w)) for w in tokens])
        factors = table.factors[:, 1:]
        cues, target, status = route(factors, binding.names, parts)
        if status != "ready" or len(cues) != 1:
            return skip("refused")
        src, cue = next(iter(cues.items()))
        c = rows(trace(encode(context)))
        if arm == "exchange":
            # Requires exactly two distinct contexts, each internally consistent.
            alternate = table.factors[(table.factors[:, 0] @ c) < .80, 0]
            if not len(alternate) or len(alternate) == len(factors) or (alternate @ alternate[0]).min() < .95:
                return skip("unknown_context")
            c = rows(alternate.mean(0))
        read = table.read({0: c, 1+src: cue}, 1+target)
        if read.status != "addressed":
            return skip(read.status)
        keep = (parts @ cue < .80) & (parts @ binding.names[target] < .80)
        words = [w for w, flag in zip(tokens, keep, strict=True) if flag]
        weights = binding.schedule(words, encode, arm)
        if weights is None:
            return skip("uncertain_instruction")
        phases = np.einsum("k,kps->ps", weights, PROGRAMS)
        source = np.vstack([read.direction, cue, binding.pause])
        a, b = math.hypot(*base)*rows(phases @ source)
        return Plan(tuple(a.tolist()), tuple(b.tolist()), dict(
            status="addressed", source=src, target=target, row=read.row, support=read.support,
            gap=read.gap, weights=weights.tolist()))
    except (ValueError, np.linalg.LinAlgError):
        return skip("degenerate")
