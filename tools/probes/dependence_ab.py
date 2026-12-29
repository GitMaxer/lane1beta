"""Common speaker panels with independently simulated outcome checks."""
from __future__ import annotations

from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import active_ab, episode_ab, predictive_data, trust_ab
from tools.probes import successor_ab as legacy
from tools.probes.stream_ab import widths
from ziwago.organism.trainer_handoff import data_sha256


BASE = "c2d5de47612504fdc86f949c89723540bccea4bb"
SOURCES = ("a", "b", "c")
MODES = ("clean", "collude", "coalition", "partial", "twin", "compromised", "refused")
ARMS = ("A", "U", "I", "B")
ROLL = ("collude/A", "collude/I", "collude/B", "partial/I", "partial/B")
inputs = active_ab.inputs


def source():
    info = trust_ab.source()
    info["files"][Path(__file__).resolve().relative_to(ROOT).as_posix()] = legacy.sha(Path(__file__))
    return info


def partial_mask(units, pairs, seed):
    """The simulator swaps three operators of each sign, preserving counts."""
    groups = {False: set(), True: set()}
    expressions = {}
    for i, j in pairs.items():
        name, = [e for e in predictive_data.EXPRESSIONS
                 if " ".join(units[i-1].split()[:-1]).endswith(" "+e)]
        expressions[i] = name
        groups[units[i-1].split()[-1] == units[j-1].split()[-1]].add(name)
    rng = random.Random(seed)
    swapped = set(rng.sample(sorted(groups[False]), 3) + rng.sample(sorted(groups[True]), 3))
    return {i for i, name in expressions.items() if name in swapped}


def respond(mode, units, pairs, subset, q):
    same = active_ab.answer(units, pairs, q)
    s = q["source"]
    if s == "sensor" and mode == "refused":
        return None
    if mode == "compromised":
        # Only the external channel lies. The speakers are honest.
        return same != (s == "sensor")
    if s == "sensor" or mode == "clean":
        return same
    corrupt = s == "a" or (mode != "twin" and s == "b") or mode in ("collude", "refused")
    affected = subset if mode == "partial" else pairs
    return same != (corrupt and ((q["left"] in affected) != (q["right"] in affected)))


def collect(core, stage, units, pairs, subset, seed):
    mode, arm = stage.split("/")
    if any(hasattr(core, k) for k in ("external_operator_stream", "operator_memory", "source_trust")):
        raise ValueError("Nonempty learning state")
    feed = core.observe_trust_stream if arm == "A" else core.observe_dependence_stream
    kwargs = dict(sources=SOURCES, budget=42)
    if arm != "A":
        kwargs.update(witness=None if arm == "U" else "sensor", seed=seed, grouped=arm != "I")
    text = " ".join(units)
    events, start = [], 0
    sizes = list(widths(seed, text))
    for size in sizes:
        end = start+size
        row = feed(text[start:end], final=end == len(text), **kwargs)
        events.extend(row["events"])
        start = end
    answer = core.answer_trust if arm == "A" else core.answer_dependence
    while (q := row["question"]) is not None:
        if q["turn"] > 42 or hasattr(core, "operator_memory") or hasattr(core, "source_trust"):
            raise RuntimeError("Premature write or excess turns")
        same = respond(mode, units, pairs, subset, q)
        row = answer(q, q["source"], same)
    if hasattr(core, "external_operator_stream") or len(events) != len(units):
        raise RuntimeError("Bad finalization")
    memory = getattr(core, "operator_memory", None)
    trust = getattr(core, "source_trust", None)
    return dict(units=units, widths=sizes, events=events, batches=row["batches"],
                memory=memory, memory_sha=data_sha256(memory), trust=trust, trust_sha=data_sha256(trust))


def acquire(core, seed, path):
    banks = {}
    _, units, pairs = next(predictive_data.corpus(seed))
    subset = partial_mask(units, pairs, seed)
    core.learning_enabled = core.online_learning_enabled = True
    core.configure_online_learning(enabled=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            for mode in MODES:
                for arm in ARMS:
                    stage = mode + "/" + arm
                    result = collect(core, stage, units, pairs, subset, seed)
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
