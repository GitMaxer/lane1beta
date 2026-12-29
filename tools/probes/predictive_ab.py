"""Pair the previous episodic stream with order-free predictive reconstruction."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import episode_ab, predictive_data
from tools.probes import successor_ab as legacy
from tools.probes.stream_ab import widths
from ziwago.organism.trainer_handoff import data_sha256


BASE = "cfd86e349b05bc898d50eb04637f7877c6834835"
ROLL = predictive_data.ROLL


def source():
    info = episode_ab.source()
    for path in (Path(__file__), Path(predictive_data.__file__)):
        info["files"][path.resolve().relative_to(ROOT).as_posix()] = legacy.sha(path)
    return info


def inputs(seed):
    for name, units, _ in predictive_data.corpus(seed):
        yield name, None, units


def collect(core, arm, units, seed):
    if hasattr(core, "external_operator_stream") or hasattr(core, "operator_memory"):
        raise ValueError("Nonempty learning state")
    feed = core.observe_episodic_stream if arm == "A" else core.observe_predictive_stream
    text = " ".join(units)
    events, batches, start = [], [], 0
    sizes = list(widths(seed, text))
    for size in sizes:
        end = start + size
        receipt = feed(text[start:end], final=end == len(text))
        events.extend(receipt["events"])
        batches.extend(receipt["batches"])
        start = end
    if hasattr(core, "external_operator_stream") or len(events) != len(units):
        raise RuntimeError("Bad finalization")
    memory = getattr(core, "operator_memory", None)
    return dict(units=units, widths=sizes, events=events, batches=batches,
                memory=memory, memory_sha=data_sha256(memory))


def acquire(core, seed, path):
    banks = {}
    core.learning_enabled = core.online_learning_enabled = True
    core.configure_online_learning(enabled=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            for name, _, units in inputs(seed):
                for arm in "AB":
                    stage = name + "/" + arm
                    result = collect(core, arm, units, seed)
                    legacy.write_line(file, stage=stage, seed=seed, **result)
                    banks[stage] = result["memory"]
                    vars(core).pop("operator_memory", None)
    finally:
        core.configure_online_learning(enabled=False)
        core.learning_enabled = core.online_learning_enabled = False
    return banks


if __name__ == "__main__":
    episode_ab.main(protocol=sys.modules[__name__])
