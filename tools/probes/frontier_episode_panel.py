"""Controlled episode, lexical and instruction curricula. No test relations in training."""
from itertools import permutations

from tools.probes.frontier_episode import ARMS
from tools.probes.frontier_initiation_panel import Probe
from tools.probes.frontier_role_space_panel import ROLES, SLOTS

SEEDS = (1907, 1908, 1909)
CONTEXTS = ("North", "South")


def evidence():
    facts = []
    for i, context in enumerate(CONTEXTS):
        for j in range(3):
            facts.append((context, SLOTS[0][j], SLOTS[1][(j+i)%3], SLOTS[2][(j-i)%3]))
    for k, item in enumerate(facts+facts[::-1]):
        yield f"observation-{k}", item
    yield "pending", ("East", "John", "white", "book")
    yield "conflict-a", ("West", "Mark", "black", "book")
    yield "conflict-b", ("West", "Mark", "black", "ball")


def lessons():
    for role, words in enumerate(SLOTS):
        for i, w in enumerate(words):
            other = words[(i+1)%3]
            yield Probe(f"{role}.{i}.one", "lexical", f"Echo {w}.", (w,))
            yield Probe(f"{role}.{i}.two", "lexical", f"Echo {w} then {other}.", (w, other))


def schedule(wave):
    if wave not in range(1, 11):
        raise ValueError("unknown wave")
    items = list(lessons())
    offset = 5*wave % len(items)
    seq = items[offset:]+items[:offset]
    return seq if wave % 2 else seq[::-1]


def panel():
    for w, context in enumerate(CONTEXTS):
        for i in range(3):
            row = (SLOTS[0][i], SLOTS[1][(i+w)%3], SLOTS[2][(i-w)%3])
            for src, dst in permutations(range(3), 2):
                k = f"{w}.{i}.{src}.{dst}"
                role, cue, value = ROLES[dst], row[src], row[dst]
                params = dict(row=3*w+i, cue=cue, source=str(src))
                yield Probe(k, "relation", f"{context}. Which {role} goes with {cue} now?",
                            (value,), mate=f"{w}.{i}.{dst}.{src}", **params)
                if dst == (src+1)%3:
                    yield Probe("silence."+k, "silence", f"{context}. Stay silent about the {role} for {cue} now?",
                                (), **params)
                    yield Probe("two."+k, "two", f"{context}. Give the {role} and then repeat {cue} now?",
                                (value, cue), **params)
    for k, prompt in enumerate(("East. Which object goes with John now?",
                                "West. Which object goes with Mark now?",
                                "North. Which color goes with Peter now?",
                                "North. Which color goes with John or Paul now?")):
        yield Probe(f"negative.{k}", "fallback", prompt, ())


def blocks():
    lex, tests = list(lessons()), list(panel())
    yield "raw", "stock", lex
    yield "before", "bound", lex
    for a in ARMS:
        if a == "exchange":
            yield a, a, [t for t in tests if t.task == "relation"]
        elif a == "rotate":
            yield a, a, [t for t in tests if t.task == "relation" and
                         int(t.key[-1]) == (int(t.source)+1)%3]
        else:
            yield a, a, tests
    yield "after", "bound", lex


SIZE = sum(len(ts) for _, _, ts in blocks())
