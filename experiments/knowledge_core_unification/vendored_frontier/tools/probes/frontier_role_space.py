"""Factorized role tensor with separate address, content and instruction paths.

No vocabulary indices, logits, ground truth, prefix or task flag enter a plan.
The small English scaffold is an explicit input interface for a research probe.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tools.probes.frontier_initiation import Plan
from tools.probes.frontier_role_index_contract import trace, terminal_question

ROLES = ("person", "color", "object")
ARMS = ("stock", "direct", "aligned", "context", "swap")
DIM = 64


def rows(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] != DIM or not np.isfinite(x).all():
        raise ValueError("invalid native code")
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm < 1e-10) or not np.isfinite(norm).all():
        raise ValueError("degenerate code")
    return x/norm


def frozen(a):
    out = np.asarray(a).copy()
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class Read:
    status: str
    direction: tuple = ()
    row: int | None = None
    support: float | None = None
    gap: float | None = None


@dataclass(frozen=True, eq=False)
class RoleTensor:
    """One CP factor per role. Memory scales with events × roles × dimension."""

    factors: np.ndarray

    def __init__(self, x):
        a = rows(x)
        if a.ndim != 3 or not 2 <= a.shape[0] <= 1024 or not 2 <= a.shape[1] <= 64:
            raise ValueError("invalid tensor shape")
        object.__setattr__(self, "factors", frozen(a))

    def read(self, cues, dest):
        """Conjunction of bounded similarities with symmetric row competition."""
        n, width, _ = self.factors.shape
        if not cues or dest in cues or any(type(i) is not int or not 0 <= i < width
                                           for i in (*cues, dest)):
            raise ValueError("invalid query axes")
        indices = sorted(cues)
        keys = rows([cues[i] for i in indices])
        if keys.shape != (len(indices), DIM):
            raise ValueError("invalid cue shape")
        scores = np.einsum("erd,rd->er", self.factors[:, indices], keys)
        eligible = np.min(scores, axis=1) >= .80
        if not eligible.any():
            return Read("missing")
        total = scores.mean(axis=1)
        best = int(np.argmax(np.where(eligible, total, -np.inf)))
        gap = float(total[best]-np.delete(total, best).max())
        if gap <= .05:
            return Read("ambiguous")
        # A soft contraction, with no row-to-token lookup. Unselected
        # events retain exponentially small influence on the read.
        mass = np.exp(10*(scores-scores[best]).sum(axis=1))
        mass /= mass.sum()
        v = rows(mass @ self.factors[:, dest])
        return Read("addressed", tuple(v.tolist()), best, float(mass[best]), gap)


@dataclass(frozen=True, eq=False)
class Calibration:
    """A low-rank map learned only from unlabelled lexical input activations."""

    source: np.ndarray
    basis: np.ndarray
    origin: np.ndarray

    @classmethod
    def fit(cls, source, prepared, ridge=.05):
        x, y = rows(source), rows(prepared)
        if (x.ndim != 2 or x.shape != y.shape or len(x) < 2
                or not math.isfinite(ridge) or ridge <= 0):
            raise ValueError("invalid calibration")
        u, v = x.mean(axis=0), y.mean(axis=0)
        a = x-u
        dual = np.linalg.solve(a@a.T+ridge*np.eye(len(a)), y-v)
        return cls(frozen(a), frozen(dual), frozen(np.stack([u, v])))

    def project(self, direction):
        x = rows(direction)-self.origin[0]
        return rows(self.origin[1]+(x @ self.source.T) @ self.basis)


def split(prompt):
    q = terminal_question(prompt)
    if not q:
        return None
    prefix = prompt.strip()[:-len(q)].rstrip()
    if not prefix.endswith("."):
        return None
    facts = [v.split() for v in prefix[:-1].split(" and ")]
    if not 2 <= len(facts) <= 16 or any(len(v) != 5 or v[1:3] != ["holds", "the"] for v in facts):
        return None
    return [(v[0], v[3], v[4]) for v in facts], q


def residual(instruction, basis):
    """Project away the current span and role space, including repeated slots."""
    _, sigma, vt = np.linalg.svd(rows(basis), full_matrices=False)
    span = vt[sigma > sigma[0]*1e-8]
    q = rows(instruction)
    return q-(q @ span.T) @ span


def route(array, names, query):
    """Resolve the requested role and one or more distinct cue roles."""
    scores = query @ names.T
    chosen = np.flatnonzero(scores.max(axis=0) >= .80)
    if len(chosen) != 1:
        return None, None, "role"
    target = int(chosen[0])
    cues = {}
    for q in query:
        values = (array @ q).max(axis=0)
        roles = np.flatnonzero(values >= .80)
        if not len(roles):
            continue
        if len(roles) > 1:
            return None, None, "collision"
        role = int(roles[0])
        if role == target or (role in cues and np.dot(cues[role], q) < .95):
            return None, None, "conflict"
        cues[role] = q
    return (cues, target, "ready") if cues else (None, None, "missing")


def plan(base, prompt, arm, encode, calibration):
    if arm not in ARMS:
        raise ValueError("unknown readout")

    def skip(status):
        return Plan(base, base, dict(status=status))

    frame = split(prompt)
    if arm == "stock" or frame is None:
        return skip("stock" if arm == "stock" else "unsupported")
    facts, question = frame
    cache = {}

    def code(w):
        if w not in cache:
            cache[w] = trace(encode(w))
        return cache[w]

    try:
        memory = RoleTensor([[code(w) for w in fact] for fact in facts])
        names = rows([code(r) for r in ROLES])
        parts = rows([code(w) for w in question[:-1].split()])
        cues, target, status = route(memory.factors, names, parts)
        if status != "ready":
            return skip(status)
        original = memory.read(cues, target)
        if original.status != "addressed":
            return skip(original.status)
        used = target
        if arm == "swap":
            variants = [i for i in range(len(ROLES)) if i not in cues and i != target]
            if not variants:
                return skip("no_alternative")
            used = variants[0]
        read = original if used == target else memory.read(cues, used)
        direct = rows(read.direction)
        v = direct if arm == "direct" else calibration.project(direct)
        context_norm, rho = None, None
        if arm == "context":
            space = np.vstack([memory.factors.reshape(-1, DIM), names])
            aux = residual(code(question), space)
            # Retain question-specific information without altering the norm.
            aux -= np.dot(aux, v)*v
            context_norm = float(np.linalg.norm(aux))
            if context_norm <= 1e-8:
                return skip("weak_context")
            angle = math.radians(20)
            u = math.cos(angle)*v+math.sin(angle)*rows(aux)
            rho = float(np.dot(v, u))
            v = u
        norm = math.hypot(*base)
        info = dict(status="addressed", source=sorted(cues), row=original.row, target=target,
                    used=used, support=original.support, gap=original.gap,
                    context_norm=context_norm, cosine=rho)
        # Keep the same directional continuation across all ordinary readouts.
        return Plan(tuple((norm*v).tolist()), tuple((norm*direct).tolist()), info)
    except (ValueError, np.linalg.LinAlgError):
        return skip("degenerate")
