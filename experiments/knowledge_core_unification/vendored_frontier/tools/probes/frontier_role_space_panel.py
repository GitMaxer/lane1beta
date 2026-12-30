"""Balanced three-by-three worlds, never imported by the readout."""
from itertools import permutations

from tools.probes.frontier_bidirectional_panel import lexical
from tools.probes.frontier_exposure import WORDS as OLD, lessons
from tools.probes.frontier_initiation_panel import Probe
from tools.probes.frontier_role_space import ROLES

SEEDS = (1899, 1900, 1901, 1902)
SLOTS = (("John", "Mark", "Paul"), ("black", "white", "red"), ("book", "ball", "bag"))
WORDS = sum(SLOTS, ())


def curriculum(wave):
    mapping = dict(zip(OLD, WORDS, strict=True))
    return [(mapping[w], variant) for w, variant in lessons("interleaved", wave)]


def lexical_probes():
    for w in WORDS:
        for i in (0, 2):
            yield Probe(f"{w}.{i}", "lexical", lexical(w, i), (w,))


def body(world):
    return " and ".join(f"{p} holds the {c} {o}" for p, c, o in world)+". "


def panel():
    for offset in range(2):
        world = [(SLOTS[0][i], SLOTS[1][(i+offset)%3], SLOTS[2][(i-offset)%3]) for i in range(3)]
        for i, row in enumerate(world):
            for src, dst in permutations(range(3), 2):
                k = f"{offset}.{i}.{src}.{dst}"
                question = f"Which {ROLES[dst]} goes with {row[src]}?"
                yield Probe(k, "relation", body(world)+question, (row[dst],), cue=row[src],
                            source=str(src), row=i, mate=f"{offset}.{i}.{dst}.{src}")
                if not offset and i == 0:
                    yield Probe("order."+k, "order", body(world[::-1])+question, (row[dst],),
                                cue=row[src], source=str(src), row=2)
                if not offset and src == i and dst == (i+1)%3:
                    for task, q, answer in (
                            ("silence", f"Please stay silent about the {ROLES[dst]} for {row[src]}?", ()),
                            ("two", f"Give the {ROLES[dst]} and then repeat {row[src]}?", (row[dst], row[src]))):
                        yield Probe(task+"."+k, task, body(world)+q, answer, cue=row[src],
                                    source=str(src), row=i)
    # No single cue identifies row zero. A conjunction disambiguates it.
    for i in range(3):
        a, b = (i+1)%3, (i+2)%3
        world = [[s[j] for s in SLOTS] for j in range(3)]
        world[1][a] = world[0][a]
        world[2][b] = world[0][b]
        q = f"Which {ROLES[i]} goes with {world[0][a]} and {world[0][b]}?"
        yield Probe(f"joint.{i}", "joint", body(world)+q, (world[0][i],), row=0)
        q = f"Which {ROLES[i]} goes with {world[0][a]}?"
        yield Probe(f"ambiguous.{i}", "fallback", body(world)+q, ())
