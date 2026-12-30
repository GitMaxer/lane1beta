"""Prospective follow-up only, separate from the primary comparison."""
from itertools import product

import design

FIRST = {3671: 0, 3673: 1, 3677: 0}
PER_ACTOR = 12


def schedule(seed, wave):
    if not 1 <= wave <= 2*PER_ACTOR:
        raise ValueError("outside sequential panel")
    actor = FIRST[seed] ^ int(wave > PER_ACTOR)
    tasks = [t for t in design.lessons(5+(wave-1) % 8)
             if not t.key.startswith("echo.") and design.PEOPLE[actor] in t.prompt]
    assert len(tasks) == 8 and all(design.PEOPLE[1-actor] not in t.prompt for t in tasks)
    return tasks


def queries():
    for i, r in product(range(4), range(2)):
        yield design.single(i, r, 2)
        yield design.pair(i, r, 2)
    yield design.Trial("silence", design.SILENT+"?", ())
