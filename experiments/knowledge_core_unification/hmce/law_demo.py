"""Revoke a UKC source after a four-step composition passes its paired tests."""

from __future__ import annotations

import json
import sys

import numpy as np

from . import HMCE, Profile
from .law_probe import AB, CD, _world


def _stream(world):
    from ..global_merge.smoke import SHARED

    sys.path.extend(map(str, SHARED))
    from knowledge_core import Evidence, KnowledgeCore

    core = KnowledgeCore(roles=("frame", "signal"))
    for i, role in enumerate(core.roles):
        core.add_anchor(role, np.eye(64)[i])
    memory = HMCE(core)
    stream = memory.open_spaces("law", "signal")
    signals = {}
    batches = []
    for rows in world.batches:
        windows = []
        for t in rows:
            ids = tuple(f"{t.group}/{j}" for j in range(len(t.signals)))
            windows.append(ids)
            for event, x in zip(ids, t.signals, strict=True):
                for w in ("a", "b"):
                    core.observe(
                        Evidence(
                            "law",
                            event + w,
                            event,
                            w,
                            t.group + w,
                            -1,
                            "append",
                            (("frame", "frame"), ("signal", "signal")),
                        )
                    )
                signals[event] = x
        batches.append(tuple(windows))
    for event, x in signals.items():
        memory.annotate("law", event, "signal", Profile(confidence=1), signal=x)
    stream.extend(batches[0])
    stream.extend(batches[1], calibration=True)
    stream.extend(batches[2], selection=True)

    def revoke():
        event = batches[2][0][0]
        group = event.split("/")[0]
        core.observe(Evidence("law", "undo", event, "a", group + "a", 0, "retract"))

    return stream, revoke


def demo():
    world = _world(7507)
    stream, revoke = _stream(world)
    lab = stream.law_space(4)
    facts, probes, held = world.challenge(7517, AB + CD)
    verdict = lab.verify(facts, probes)
    before = verdict.predict(held[0].before)
    revoke()
    after = verdict.predict(held[0].before)
    return {
        "traces": sum(map(len, world.batches)),
        "laws": len(lab.atoms),
        "verdict": verdict.status,
        "before": before.status,
        "after": after.status,
        "stale_windows": len(stream.stale),
        "execution": before.execution_permitted or after.execution_permitted,
    }


if __name__ == "__main__":
    print(json.dumps(demo(), sort_keys=True, allow_nan=False))
