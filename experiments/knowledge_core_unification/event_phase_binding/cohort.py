"""Frozen teaching and scoring inventory. No truth fields in the sensory path."""
from itertools import product

import design
from prompts import SILENT, ask

PRIMARY = {4547: 0, 4561: 1}
FOLLOWUP = {4613: 0, 4621: 1}
CONFIRM = {4721: 0, 4729: 1}
FRESH = {4801: 0, 4813: 1}
CONTRAST = {**CONFIRM, **FRESH}
FIRST = {**PRIMARY, **FOLLOWUP, **CONTRAST}
WORDS = ("Jack", "Rose", "Sam", "Kate")


def vocabulary(seed):
    return ("Lake", "Oak", "Snow", "Gold") if seed in CONTRAST else WORDS


def item(i, r, w, flip, seed):
    trial = design.single(i, r, w)
    code = vocabulary(seed)[design.PAIRS[i][r]]
    length = 1 + ((i // 2) ^ (i % 2) ^ r ^ flip)
    return design.Trial(trial.key, trial.prompt, (code,) * length)


def lessons(seed, wave, flip):
    if not 1 <= wave <= 12 or flip not in (0, 1):
        raise ValueError("outside declared schedule")
    actor = FIRST[seed] ^ int(wave > 6)
    rows = [item(actor*2+p, r, wave % 2, flip, seed) for p, r in product(range(2), repeat=2)]
    n = wave % 4
    rows = rows[n:] + rows[:n]
    return rows if wave % 2 else rows[::-1]


def held(seed, mid, flip):
    return [item(i, r, w, flip, seed) for i, r, w in product(range(4), range(2), (2, 3))
            if not mid or (i // 2 == FIRST[seed] and w == 2)]


def negatives():
    return [design.Trial("silence", SILENT+"?", ()),
            design.Trial("unknown", ask(("East", "Alice", "giver"), 2)+"?", ()),
            design.Trial("conflict", ask(("West", "Alice", "giver"), 2)+"?", ()),
            design.Trial("revoked", design.single(0, 1, 2).prompt, ())]
