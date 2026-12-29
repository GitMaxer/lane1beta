"""Named source interventions on the two frozen 114-utterance panels."""
from __future__ import annotations

from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import active_ab as prior, episode_ab, predictive_data
from tools.probes import successor_ab as legacy
from tools.probes.stream_ab import widths
from ziwago.organism.trainer_handoff import data_sha256


BASE = "fa669c8849c2f62e8eb59aba03cb208f82e0d4d7"
SOURCES = ("a", "b", "c")
BUDGET = 42
MODES = ("clean", "two", "invert", "twin", "collude", "coin", "silent")
ROLL = ("two/A", "two/B", "invert/A", "invert/B")
inputs = prior.inputs


def source():
    info = prior.source()
    info["files"][Path(__file__).resolve().relative_to(ROOT).as_posix()] = legacy.sha(Path(__file__))
    return info


def respond(units, pairs, mode, speaker, q, seed):
    """A simulator behind a one-bit interface. It never sees learned beliefs."""
    same = prior.answer(units, pairs, q)
    if mode == "silent":
        return None
    if mode == "coin":
        return bool(random.Random(1000*seed + q["turn"]).getrandbits(1))
    if mode == "two":
        return same != (q["turn"] in (7, 10))
    if mode == "invert":
        return same != (speaker == SOURCES[0])
    if mode == "collude" or (mode == "twin" and speaker == SOURCES[0]):
        # A consistent reversal of all operators flips only mixed pairs.
        return same != ((q["left"] in pairs) != (q["right"] in pairs))
    return same


def collect(core, arm, mode, units, pairs, seed):
    if any(hasattr(core, k) for k in ("external_operator_stream", "operator_memory", "source_trust")):
        raise ValueError("Nonempty learning state")
    feed = core.observe_trust_stream if arm == "B" else core.observe_active_stream
    kwargs = dict(sources=SOURCES) if arm == "B" else dict(policy="robust", seed=seed)
    text = " ".join(units)
    events, start = [], 0
    sizes = list(widths(seed, text))
    for size in sizes:
        end = start+size
        row = feed(text[start:end], final=end == len(text), budget=BUDGET, **kwargs)
        events.extend(row["events"])
        start = end
    while (q := row["question"]) is not None:
        if q["turn"] > BUDGET or hasattr(core, "operator_memory") or hasattr(core, "source_trust"):
            raise RuntimeError("Premature write or excess turns")
        speaker = q["source"] if arm == "B" else SOURCES[(q["turn"]-1) % len(SOURCES)]
        same = respond(units, pairs, mode, speaker, q, seed)
        if arm == "A":
            row = core.answer_clarification(q, same)
        else:
            row = core.answer_trust(q, speaker, same)
    if hasattr(core, "external_operator_stream") or len(events) != len(units):
        raise RuntimeError("Bad finalization")
    memory = getattr(core, "operator_memory", None)
    trust = getattr(core, "source_trust", None)
    return dict(units=units, widths=sizes, events=events, batches=row["batches"],
                memory=memory, memory_sha=data_sha256(memory), trust=trust, trust_sha=data_sha256(trust))


def acquire(core, seed, path):
    banks = {}
    _, units, pairs = next(predictive_data.corpus(seed))
    core.learning_enabled = core.online_learning_enabled = True
    core.configure_online_learning(enabled=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            for mode in MODES:
                for arm in "AB":
                    stage = mode + "/" + arm
                    result = collect(core, arm, mode, units, pairs, seed)
                    legacy.write_line(file, stage=stage, seed=seed, **result)
                    banks[stage] = result["memory"]
                    vars(core).pop("operator_memory", None)
                    vars(core).pop("source_trust", None)
    finally:
        core.configure_online_learning(enabled=False)
        core.learning_enabled = core.online_learning_enabled = False
    return banks


if __name__ == "__main__":
    episode_ab.main(protocol=sys.modules[__name__])
