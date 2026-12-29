"""Counterfactual identification on the unchanged 114-utterance stream."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import dependence_ab as baseline, episode_ab, predictive_data
from tools.probes import successor_ab as legacy
from tools.probes.stream_ab import widths
from ziwago.organism.trainer_handoff import data_sha256


BASE = "63442c4d8228f5d4f64b7b4f1ae74b7fbc479542"
MODES = ("clean", "poison", "abstain", "glitch", "missing", "spoof")
STAGES = tuple(f"{m}/{a}" for m in MODES for a in ("A", "R", "B")) + ("poison/S", "poison/E")
ROLL = ("poison/A", "poison/R", "poison/B")
inputs = baseline.inputs


def source():
    info = baseline.source()
    info["files"][Path(__file__).resolve().relative_to(ROOT).as_posix()] = legacy.sha(Path(__file__))
    return info


class Switch:
    """Reset a binary actuator, run 2–3 commands and expose only the final state."""

    def __init__(self, switches):
        self.switches = switches

    def execute(self, start, operators):
        if type(start) is not bool or len(operators) not in (2, 3):
            raise ValueError("Invalid program")
        state = start
        for key in operators:
            if self.switches[tuple(key)] == -1:
                state = not state
        return state


class Fixture:
    """Only the simulator can see hidden training pairs, world IDs and fault flags."""

    def __init__(self, reader, units, pairs):
        self.colors = {i: line.split()[-1] for i, line in enumerate(units, 1)}
        self.commands = {}
        truth = {}
        for i, j in pairs.items():
            name, = [e for e in predictive_data.EXPRESSIONS
                     if " ".join(units[i-1].split()[:-1]).endswith(" "+e)]
            key = tuple(reader.encode_text(name))
            self.commands[i] = key
            sign = 1 if self.colors[i] == self.colors[j] else -1
            if truth.setdefault(key, sign) != sign:
                raise ValueError("Conflicting command")
        if len(truth) != 12:
            raise ValueError("Invalid switch inventory")
        # Preserve the multiset of outcomes per subject, accounting for the
        # input color of each command. A balanced output need not balance signs.
        tracks = [[i for i in pairs if units[i-1].split()[1] == head]
                  for head in predictive_data.ORIGINAL]
        self.worlds = []
        for signs in product((-1, 1), repeat=len(truth)):
            world = dict(zip(sorted(truth), signs, strict=True))
            if all(sorted(self.colors[pairs[i]] for i in track) ==
                   sorted(self.colors[i] if world[self.commands[i]] == 1 else
                          ("purple." if self.colors[i] == "orange." else "orange.")
                          for i in track) for track in tracks):
                self.worlds.append(world)
        if len(self.worlds) != 924:
            raise ValueError("Unexpected scenario count")
        self.target = self.worlds.index(truth)

    def report(self, q, world):
        i, j = q["left"], q["right"]
        equal = self.colors[i] == self.colors[j]
        return equal == (self.worlds[world][self.commands[i]] > 0)

    def respond(self, mode, q):
        rumor = self.target if mode == "clean" else 3 if mode == "abstain" else 4
        if q["action"] == "report":
            return self.report(q, rumor)
        if mode == "missing":
            return None
        actual = rumor if mode == "spoof" else self.target
        if q["action"] == "observe":
            terminal = self.report(q, actual)
            first = q["turn"] == 37
        else:
            terminal = Switch(self.worlds[actual]).execute(q["start"], q["operators"])
            first = q["turn"] == 25
        return terminal != (mode == "glitch" and first)


def collect(core, stage, units, seed, fixture):
    mode, arm = stage.split("/")
    if any(hasattr(core, k) for k in ("external_operator_stream", "operator_memory", "source_trust")):
        raise ValueError("Nonempty learning state")
    kwargs = dict(sources=baseline.SOURCES, budget=39, seed=seed)
    if arm == "A":
        feed, answer = core.observe_dependence_stream, core.answer_dependence
        kwargs["witness"] = "sensor"
    else:
        feed, answer = core.observe_counterfactual_stream, core.answer_counterfactual
        kwargs["policy"] = "random" if arm == "R" else "active"
        if arm == "S":
            kwargs["budget"] = 27  # Same number of external bits as the old witness.
        if arm == "E":
            kwargs.update(sources=(), budget=15)
    text = " ".join(units)
    events, start = [], 0
    sizes = list(widths(seed, text))
    for size in sizes:
        end = start+size
        row = feed(text[start:end], final=end == len(text), **kwargs)
        events.extend(row["events"])
        start = end
    while (q := row["question"]) is not None:
        if q["turn"] > kwargs["budget"] or hasattr(core, "operator_memory"):
            raise RuntimeError("Premature write or excess turns")
        row = answer(q, q["source"], fixture.respond(mode, q))
    if (hasattr(core, "external_operator_stream") or hasattr(core, "source_trust")
            or len(events) != len(units)):
        raise RuntimeError("Bad finalization")
    memory = getattr(core, "operator_memory", None)
    return dict(units=units, widths=sizes, events=events, batches=row["batches"],
                memory=memory, memory_sha=data_sha256(memory))


def acquire(core, seed, path):
    banks = {}
    _, units, pairs = next(predictive_data.corpus(seed))
    fixture = Fixture(core, units, pairs)
    core.learning_enabled = core.online_learning_enabled = True
    core.configure_online_learning(enabled=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            for stage in STAGES:
                result = collect(core, stage, units, seed, fixture)
                legacy.write_line(file, stage=stage, seed=seed, **result)
                banks[stage] = result["memory"]
                vars(core).pop("operator_memory", None)
    finally:
        core.configure_online_learning(enabled=False)
        core.learning_enabled = core.online_learning_enabled = False
    return banks


if __name__ == "__main__":
    episode_ab.main(protocol=sys.modules[__name__])
