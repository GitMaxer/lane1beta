"""03.3.4 secondary study. Equal exposure counts with two orders of introduction."""
from tools.probes.frontier_bidirectional_panel import WORDS, lexical, panel, schedule
from tools.probes.frontier_initiation_panel import Probe

SEEDS = (1897, 1898)
ORDERS = ("blocked", "interleaved")
SIZES = (24, 24, 24, 30, 30, 30)


def lessons(order, wave):
    if order not in ORDERS or wave not in range(1, 7):
        raise ValueError("invalid curriculum")
    if order == "blocked" and wave <= 3:
        return list(schedule("small", wave))
    # Rotate and reverse complete rounds. Only wave boundaries can cut
    # a round in interleaved mode. Both words and templates are balanced.
    words = WORDS if order == "interleaved" else WORDS[4:]
    offset = 0 if order == "interleaved" else 72
    stream = []
    for rep in range(18):
        k = (1+rep) % len(words)
        seq = words[k:]+words[:k]
        stream.extend((w, rep % 2) for w in (seq if rep % 2 == 0 else seq[::-1]))
    start = sum(SIZES[:wave-1])-offset
    return stream[start:start+SIZES[wave-1]]


def lexicon():
    for w in WORDS:
        for i in (0, 2):
            yield Probe(f"{w}.{i}", "lexical", lexical(w, i), (w,))


def trials():
    table = {t.key: t for t in panel("expanded")}
    for t in table.values():
        yield Probe(t.key, "relation", t.prompt, (t.target,), t.foil,
                    table[t.mate].target, t.source, t.expected_row, t.mate)
