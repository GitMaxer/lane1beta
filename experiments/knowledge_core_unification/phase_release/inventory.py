"""Fixed, pre-outcome evaluation and teaching inventory."""
from itertools import product

import design
import retention_panel as panel

SOURCE = {3701: 3671, 3709: 3673, 3719: 3677}
FIRST = {k: panel.FIRST[v] for k, v in SOURCE.items()}
MODES = ("field", "legacy")
ARMS = ("live", "hold", "sham", "attenuate", "clock", "global", "raw", "external", "stock")


def schedule(seed, wave):
    return panel.schedule(SOURCE[seed], wave)


def queries():
    yield from panel.queries()
    for i, r in product(range(4), range(2)):
        yield design.pair(i, r, 3)
        kind, other = ("self", (i, r)) if r == 0 else ("equal", (3-i, 1-r))
        t = design.question(f"{kind}.{i}", [(i, r), other], 3)
        assert t.answer[0] == t.answer[1]
        yield t


def blocks(mode, seed, mid):
    if mid:
        tests = [t for t in panel.queries() if design.PEOPLE[FIRST[seed]] in t.prompt or not t.answer]
        yield "mid", "live" if mode == "field" else "release", "normal", tests
        return
    for name in ARMS if mode == "field" else ("release", "hold", "unforced", "stock"):
        yield name, name, "normal", list(queries())
    if mode == "field":
        # Identical literal AB input, only the B evidence is withdrawn.
        tests = []
        for i in range(4):
            a, ab = design.single(i, 0, 2), design.pair(i, 0, 2)
            tests.extend([a, design.Trial(ab.key, ab.prompt, a.answer)])
        yield "revoke", "live", "revoke", tests
        denied = next(b[-1] for b in design.blocks() if b[0] == "denied")
        yield "denied", "live", "normal", denied
        yield "fallback", "raw", "normal", denied


def validate():
    all_tests = list(queries())
    assert len({t.prompt for t in all_tests}) == len(all_tests) == 33
    for seed in SOURCE:
        train = [t for w in range(1, 25) for t in schedule(seed, w)]
        assert len(train) == 192 and sum(1+len(t.answer) for t in train) == 480
        assert not {t.prompt for t in train}.intersection(t.prompt for t in all_tests)
        assert not {t.answer for t in train}.intersection(t.answer for t in all_tests if len(t.answer) == 2)
        assert all(w not in t.prompt for w in design.VALUES for t in train+all_tests)
        for t in all_tests+train:
            assert len({c.start % 64 for c in design.parse(t.prompt)}) == len(design.parse(t.prompt))
