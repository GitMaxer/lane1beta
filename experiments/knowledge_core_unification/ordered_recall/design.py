"""Frozen teaching and scoring inventory. Used outside the query router."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product

from prompts import PEOPLE, PLACES, ROLES, SILENT, ask, parse

SEEDS = (3617, 3623, 3631)
TEACH = ("native_mix", "focus")
TURNS = ("off", "aligned", "sham", "small", "small_sham")
EVENTS = tuple(product(PEOPLE, PLACES))
VALUES = ("John", "Paul", "Mary", "Mark")
PAIRS = ((0, 1), (2, 3), (3, 2), (1, 0))
WAVES = 12


@dataclass(frozen=True)
class Trial:
    key: str
    prompt: str
    answer: tuple


def key(i, r):
    person, place = EVENTS[i]
    return place, person, ROLES[r]


def value(i, r):
    return VALUES[PAIRS[i][r]]


def question(tag, slots, wrapper, copy=False):
    chunks = [ask(key(i, r), wrapper) for i, r in slots]
    words = tuple(value(i, r) for i, r in slots)
    if copy:
        chunks[-1] = "Repeat "+words[-1]
    return Trial(tag, ", then ".join(chunks)+"?", words)


def single(i, r, w):
    return question(f"{'AB'[r]}{i}.{w}", [(i, r)], w)


def pair(i, r, w):
    return question(f"{('AB', 'BA')[r]}{i}.{w}", [(i, r), (i, 1-r)], w)


def lessons(wave):
    if not 1 <= wave <= WAVES:
        raise ValueError("undeclared wave")
    w = wave % 2
    items = [single(i, 0, w) for i in range(4)]
    if wave > 4:
        items.extend(single(i, 1, w) for i in range(4))
        # Training doubles join different contexts, never both attributes of a test event.
        for i, r in product(range(4), range(2)):
            items.append(question(f"cross.{i}.{r}.{w}", [(i, r), (i ^ 1, 1-r)], w))
        items.extend(Trial("echo."+v, "Repeat "+v+"?", (v,)) for v in VALUES)
    n = (wave*3) % len(items)
    items = items[n:] + items[:n]
    return items if wave % 2 else items[::-1]


def blocks():
    singles = [single(i, r, 2) for i, r in product(range(4), range(2))]
    doubles = [pair(i, r, w) for i, r, w in product(range(4), range(2), (2, 3))]
    silent = [Trial("silence", SILENT+"?", ())]
    for turn in TURNS:
        yield turn, turn, "release", "normal", singles+doubles+silent
    for end in ("hold", "unforced"):
        yield end, "aligned", end, "normal", singles+doubles
    yield "stock", "off", "unforced", "stock", singles+doubles+silent
    yield "copy", "aligned", "release", "normal", [
        question(f"copy.{i}.{r}", [(i, r), (i, 1-r)], 2, copy=True)
        for i, r in product(range(4), range(2))]
    yield "swap", "aligned", "release", "normal", [
        question(f"swap.{i}", [(i, 0), (i ^ 1, 1)], 3) for i in range(4)]
    yield "revoke", "aligned", "release", "revoke", [
        t for i in range(4) for t in (single(i, 0, 2), single(i, 1, 2), pair(i, 0, 2))]
    yield "denied", "aligned", "release", "normal", [
        Trial(place, ask((place, "Alice", "giver"), 2)+"?", None) for place in ("East", "West")]
    yield "fallback", "off", "unforced", "stock", [
        Trial(place, ask((place, "Alice", "giver"), 2)+"?", None) for place in ("East", "West")]


def prior():
    return [single(i, 0, 2) for i in range(4)]


def validate():
    train = [t for w in range(1, WAVES+1) for t in lessons(w)]
    tests = [t for b, _, _, _, ts in blocks() if b == "aligned" for t in ts]
    held = {t.answer for t in tests if len(t.answer) == 2}
    assert not held.intersection(t.answer for t in train)
    assert not {t.prompt for t in train}.intersection(t.prompt for t in tests)
    assert len(set(Counter(v for t in train for v in t.answer).values())) == 1
    for t in train + tests:
        parts = parse(t.prompt)
        if all(c.role in ROLES for c in parts):
            assert all(v not in t.prompt for v in VALUES)
    return dict(presentations=len(train), calls=sum(1+len(t.answer) for t in train),
                responses=len(prior())+sum(len(b[-1]) for b in blocks()))
