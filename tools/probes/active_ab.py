"""Active binary feedback on the original 114 utterances, then free Flat decoding."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import episode_ab, predictive_ab, predictive_data
from tools.probes import successor_ab as legacy
from tools.probes.stream_ab import widths
from ziwago.organism.trainer_handoff import data_sha256


BASE = "6e4be5edfeb37575b651c113ff01f56b55d45b15"
ROLL = ("passive", "random10", "direct10", "gain10", "gain11", "twin11", "error", "repair")
ARMS = {
    "random10": ("random", 10), "direct10": ("direct", 10),
    "gain10": ("gain", 10), "gain11": ("gain", 11), "twin11": ("gain", 11),
    "silent": ("gain", 11), "error": ("gain", 11),
    "repair": ("robust", 15), "robust": ("robust", 15),
}
PINS = {
    71: "4956d827db863008e9fe2896dd6a07f1743476848237cdebe3fc84ae05b80f2b",
    83: "d9e70d24ceb52b7d9159bd8497d0d4e0863fe24846c953b6712ac007cac5cc5b",
}


def source():
    info = predictive_ab.source()
    info["files"][Path(__file__).resolve().relative_to(ROOT).as_posix()] = legacy.sha(Path(__file__))
    return info


def inputs(seed):
    name, units, _ = next(predictive_data.corpus(seed))
    yield name, None, units


def alternative(seed):
    path = ROOT / f"reports/research/predictive_reconstruction/seed{seed}/witnesses.csv"
    if legacy.sha(path) != PINS[seed]:
        raise ValueError("Alternative world changed")
    with path.open(encoding="utf-8") as file:
        return {int(r["claim"]): int(r["alternative_fact"]) for r in csv.DictReader(file)}


def answer(units, pairs, question):
    """Simulated interlocutor. Only one boolean crosses into the learner."""
    def outcome(pos):
        return units[pairs.get(pos, pos)-1].split()[-1]
    return outcome(question["left"]) == outcome(question["right"])


def collect(core, stage, units, pairs, seed):
    if stage == "passive":
        return predictive_ab.collect(core, "B", units, seed)
    if hasattr(core, "external_operator_stream") or hasattr(core, "operator_memory"):
        raise ValueError("Nonempty learning state")
    policy, budget = ARMS[stage]
    text = " ".join(units)
    events, start = [], 0
    sizes = list(widths(seed, text))
    for size in sizes:
        end = start + size
        row = core.observe_active_stream(text[start:end], final=end == len(text),
                                         budget=budget, policy=policy, seed=seed)
        events.extend(row["events"])
        start = end
    while (q := row["question"]) is not None:
        if hasattr(core, "operator_memory") or q["turn"] > budget:
            raise RuntimeError("Premature write or excess questions")
        reply = answer(units, pairs, q)
        if stage == "silent":
            reply = None
        elif stage in ("error", "repair") and q["turn"] == 1:
            reply = not reply
        row = core.answer_clarification(q, reply)
    if hasattr(core, "external_operator_stream") or len(events) != len(units):
        raise RuntimeError("Bad finalization")
    memory = getattr(core, "operator_memory", None)
    return dict(units=units, widths=sizes, events=events, batches=row["batches"],
                memory=memory, memory_sha=data_sha256(memory))


def acquire(core, seed, path):
    banks = {}
    _, units, pairs = next(predictive_data.corpus(seed))
    core.learning_enabled = core.online_learning_enabled = True
    core.configure_online_learning(enabled=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            for stage in ("passive", *ARMS):
                links = alternative(seed) if stage == "twin11" else pairs
                result = collect(core, stage, units, links, seed)
                legacy.write_line(file, stage=stage, seed=seed, **result)
                banks[stage] = result["memory"]
                vars(core).pop("operator_memory", None)
    finally:
        core.configure_online_learning(enabled=False)
        core.learning_enabled = core.online_learning_enabled = False
    return banks


if __name__ == "__main__":
    episode_ab.main(protocol=sys.modules[__name__])
