"""03.3.6 replication panel. Replace all nine words without changing the relation graph."""
from __future__ import annotations

import re
from dataclasses import replace

from tools.probes.frontier_continuation import blocks as primary_blocks
from tools.probes.frontier_episode_panel import evidence as primary_evidence, schedule as primary_schedule
from tools.probes.frontier_role_space_panel import WORDS as ORIGINAL

SEEDS = (1913, 1914, 1915)
CONDITIONS = ("reference", "combined")
WORDS = ("Alice", "David", "James", "blue", "green", "yellow", "car", "cup", "door")
MAPPING = dict(zip(ORIGINAL, WORDS, strict=True))
PATTERN = re.compile(r"\b("+"|".join(ORIGINAL)+r")\b")


def convert(t):
    return replace(t, prompt=PATTERN.sub(lambda m: MAPPING[m.group()], t.prompt),
                   answer=tuple(MAPPING[w] for w in t.answer), cue=MAPPING.get(t.cue, t.cue))


def schedule(wave):
    return [convert(t) for t in primary_schedule(wave)]


def evidence():
    for key, words in primary_evidence():
        yield key, tuple(MAPPING.get(w, w) for w in words)


def blocks():
    for block, arm, ts in primary_blocks():
        yield block, arm, [convert(t) for t in ts]


def run(root, seed, condition):
    from contextlib import ExitStack
    from tools.probes import frontier_continuation_native as native
    from tools.probes.frontier_geometry_native import hook

    if seed not in SEEDS or condition not in CONDITIONS:
        raise ValueError("outside replication panel")
    with ExitStack() as stack:
        stack.enter_context(hook(native.study, "blocks", blocks))
        # measure() tokenizes a dummy reference before its evaluation transaction
        # for silence and fallback. Use an already registered word. A fresh
        # lookup from the primary vocabulary can populate the owner's BPE cache.
        stack.enter_context(hook(native.capture.observer, "WORDS", WORDS))
        for name, value in (("schedule", schedule), ("evidence", evidence), ("WORDS", WORDS)):
            stack.enter_context(hook(native.capture, name, value))
        native.run(root, seed, condition)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--condition", choices=CONDITIONS, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = cli.parse_args()
    run(args.assets, args.seed, args.condition)
