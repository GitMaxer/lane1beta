"""Exploratory late ablations. These never enter the 03.3.3 gate."""
from __future__ import annotations

import math

from tools.probes.frontier_bidirectional import apply, compile_scene
from tools.probes.frontier_factor import tangent
from tools.probes.frontier_role_index_contract import blend, trace, unit
from tools.probes.frontier_sparse_events import split_frame

ARMS = ("dual", "mute", "axis", "anti")


def intervene(base, prompt, arm, encode):
    if arm not in ARMS:
        raise ValueError("invalid echo arm")
    reference, receipt = apply(base, prompt, "dual", encode)
    if arm == "dual" or receipt["status"] != "addressed":
        return reference.vector, receipt
    parts, question = split_frame(prompt)
    scene = compile_scene(parts, encode)
    direction, _, _ = scene.read(receipt["source"], receipt["row"])
    if arm == "mute":
        t = tangent(direction, unit(base))
        scale = receipt["budget"]/receipt["projected"]
        term = tuple(scale*x for x in t)
        # Reconstruct the reference to ensure that only the question term is omitted.
        if blend(base, (trace(encode(question)), term)) != reference:
            raise ValueError("mismatched reference")
        return blend(base, (term,)).vector, receipt
    # Deliberately stronger than a bounded tangent update. Isolate the
    # centered role contrast, with no residual from the native base or cue.
    sign = 1 if arm == "axis" else -1
    norm = math.hypot(*base)
    return tuple(sign*norm*x for x in unit(direction)), receipt
