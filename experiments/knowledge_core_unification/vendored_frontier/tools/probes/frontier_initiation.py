"""03.3.4. Prompt-only read directions for the first and later native calls."""
from __future__ import annotations

import math
from dataclasses import dataclass

from tools.probes.frontier_bidirectional import compile_scene
from tools.probes.frontier_echo import intervene
from tools.probes.frontier_factor import tangent
from tools.probes.frontier_role_index_contract import unit
from tools.probes.frontier_sparse_events import dot, split_frame

ARMS = ("stock", "dual", "half", "axis", "low", "start", "high", "minus",
        "sham", "opposite", "scene", "sustain")
CONTROL_ARMS = ("stock", "axis", "start", "sustain")
DEGREES = {"low": 15, "high": 45, "minus": -30}


@dataclass(frozen=True)
class Plan:
    first: tuple
    later: tuple
    route: dict
    cosine: float | None = None
    common: float | None = None


def orthogonal(v, *basis):
    for u in basis:
        v = tangent(v, u)
    return unit(v)


def plan(base, prompt, arm, encode):
    """No expected answer, scores, role tags, task ID or stop flag as input."""
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm == "stock":
        return Plan(base, base, {"status": "stock"})
    ref, info = intervene(base, prompt, "dual" if arm == "dual" else "axis", encode)
    if info["status"] != "addressed":
        return Plan(base, base, info)
    if arm == "dual":
        return Plan(ref, ref, info)
    d, norm = unit(ref), math.hypot(*base)
    if arm == "axis":
        return Plan(ref, ref, info, 1., 0.)
    if arm == "half":
        v = unit(tuple(x+y for x, y in zip(unit(base), d, strict=True)))
        q = tuple(norm*x for x in v)
        return Plan(q, q, info, dot(v, d))

    # Both spans contribute equally, irrespective of the selected row.
    # This can restore a component of a lexical code. It is not a learned
    # grammar, an independent speech center, or a latent memory write.
    parts, _ = split_frame(prompt)
    codes = compile_scene(parts, encode).bank.codes
    role = "right" if info["source"] == "left" else "left"
    keys = sorted(codes) if arm == "scene" else [role+"0", role+"1"]
    center = tuple(math.fsum(codes[k][i] for k in keys)/len(keys) for i in range(len(d)))
    shared = orthogonal(center, d)
    c = shared
    if arm == "sham":
        # Fixed, unrelated tangent matched in angle and norm.
        c = orthogonal(tuple(math.sin((i+1)*1.71) for i in range(len(d))), d, shared)
    angle = math.radians(DEGREES.get(arm, 30))
    sign = -1 if arm == "opposite" else 1
    v = tuple(sign*math.cos(angle)*x+math.sin(angle)*y for x, y in zip(d, c, strict=True))
    q = tuple(norm*x for x in v)
    return Plan(q, q if arm == "sustain" else ref, info, dot(v, d), dot(v, shared))
