"""One mixed UKC ledger. Retract review evidence for a transferred rule and read again."""

from __future__ import annotations

import json
import sys

import numpy as np

from . import HMCE, Profile
from .evolution_probe import _world


def demo():
    from ..global_merge.smoke import SHARED

    sys.path.extend(map(str, SHARED))
    from knowledge_core import Evidence, KnowledgeCore

    data = [
        _world(seed, name)
        for seed, name in ((6701, "split"), (6703, "merge"), (6709, "rotated"))
    ]
    core = KnowledgeCore(roles=("frame", "signal"))
    memory = HMCE(core)
    for i, name in enumerate(core.roles):
        core.add_anchor(name, np.eye(64)[i])
    batches = []
    observations = {}
    group = 0
    for part in range(3):
        windows = []
        for dataset in data:
            for t in dataset[part]:
                group += 1
                ids = tuple(f"{group}/{j}" for j in range(len(t.signals)))
                windows.append(ids)
                for event, x in zip(ids, t.signals, strict=True):
                    for w in ("a", "b"):
                        core.observe(
                            Evidence(
                                "mixed",
                                event + w,
                                event,
                                w,
                                f"{group}{w}",
                                -1,
                                "append",
                                (("frame", "frame"), ("signal", "signal")),
                            )
                        )
                    observations[event] = x
        batches.append(tuple(windows))
    for event, x in observations.items():
        memory.annotate("mixed", event, "signal", Profile(confidence=1), signal=x)
    stream = memory.open_spaces("mixed", "signal")
    stream.extend(batches[0])
    stream.extend(batches[1], calibration=True)
    stream.extend(batches[2], selection=True)
    # Choose a transferred source by model membership, without consulting test labels.
    keys = set(stream.transfers)
    test = [t for t in data[2][3] if stream.locate(t.signals[0]).key in keys]
    report = {
        "steps": [t.kind for t in stream.trials if t.status == "accepted"],
        "initial": stream.diagnostics["initial_spaces"],
        "current": len(stream.spaces),
        "families": len(stream.rotation_classes),
        "transfers": len(keys),
        "queries": len(test),
    }
    if test:
        x = test[0].signals[0]
        report["before"] = stream.predict(x).status
        selected = [
            ids for ids in batches[2] if stream.locate(observations[ids[0]]).key in keys
        ]
        for first, *_ in selected:
            group = first.split("/")[0]
            core.observe(
                Evidence("mixed", "undo" + first, first, "a", group + "a", 0, "retract")
            )
        prediction = stream.predict(x)
        report.update(
            stale=len(stream.stale),
            remaining=len(stream.transfers),
            after=prediction.status,
            execution=prediction.execution_permitted,
        )
    return report


if __name__ == "__main__":
    print(json.dumps(demo(), sort_keys=True, allow_nan=False))
