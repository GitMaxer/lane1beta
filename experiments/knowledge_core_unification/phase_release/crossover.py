"""Separate falsification panel. One verified occurrence in every factual trial."""
from __future__ import annotations

from collections import Counter
from itertools import product

import design
import inventory

MODES = ("forward", "inverse")
ARMS = ("live", "clock", "hold", "sham", "stock")


class Panel:
    SOURCE = inventory.SOURCE
    FIRST = inventory.FIRST

    def __init__(self, mode):
        self.flip = MODES.index(mode)

    def trial(self, i, r, w):
        # A teacher-only convention for how to voice one fact. It never enters sense().
        t = design.single(i, r, w)
        twice = (i // 2) ^ (i % 2) ^ r ^ self.flip
        return design.Trial(t.key, t.prompt, t.answer*(1+twice))

    def schedule(self, seed, wave):
        if not 1 <= wave <= 24:
            raise ValueError("outside sequential panel")
        actor = self.FIRST[seed] ^ int(wave > 12)
        items = [self.trial(i, r, w) for i, r, w in product(range(4), range(2), range(2))
                 if i // 2 == actor]
        n = (wave*3) % len(items)
        items = items[n:] + items[:n]
        return items if wave % 2 else items[::-1]

    def blocks(self, mode, seed, mid):
        assert self.flip == MODES.index(mode)
        items = [self.trial(i, r, w) for i, r, w in product(range(4), range(2), (2, 3))
                 if not mid or i // 2 == self.FIRST[seed]]
        items.append(design.Trial("silence", design.SILENT+"?", ()))
        if mid:
            yield "mid", "live", "normal", items
        else:
            for arm in ARMS:
                yield arm, arm, "normal", items

    def validate(self):
        for seed in self.SOURCE:
            train = [t for w in range(1, 25) for t in self.schedule(seed, w)]
            held = next(self.blocks(MODES[self.flip], seed, False))[-1]
            assert len(train) == 192 and sum(len(t.answer)+1 for t in train) == 480
            assert Counter(x for t in train for x in t.answer) == {x: 72 for x in design.VALUES}
            assert not {t.prompt for t in train}.intersection(t.prompt for t in held)
            assert all(len(design.parse(t.prompt)) == 1 for t in train+held)
            assert all(w not in t.prompt for w in design.VALUES for t in train+held)
            assert Counter(len(t.answer) for t in held) == {0: 1, 1: 8, 2: 8}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import run

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--seed", required=True, type=int, choices=tuple(inventory.SOURCE))
    cli.add_argument("--mode", required=True, choices=MODES)
    args = cli.parse_args()
    with run.hook(run, "panel", Panel(args.mode)):
        run.run(args.assets, args.seed, args.mode)
