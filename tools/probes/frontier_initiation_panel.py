"""Locked paired cohorts. No evaluation labels are passed to the intervention."""
from dataclasses import dataclass

from tools.probes.frontier_bidirectional_panel import PHASES, lexical, schedule
from tools.probes.frontier_transfer import COHORTS, transfer

SEEDS = tuple(range(1889, 1897))


@dataclass(frozen=True)
class Probe:
    key: str
    task: str
    prompt: str
    answer: tuple
    foil: str | None = None
    cue: str | None = None
    source: str | None = None
    row: int | None = None
    mate: str | None = None


def cohort(seed):
    if seed not in SEEDS:
        raise ValueError("unexpected seed")
    return seed if seed in COHORTS else seed-4


def lessons(seed, wave):
    words, _ = transfer(cohort(seed))
    mapping = dict(zip(PHASES["small"], words, strict=True))
    return [(mapping[w], i) for w, i in schedule("small", wave)]


def probes(seed):
    words, trials = transfer(cohort(seed))
    by_key = {t.key: t for t in trials}
    for t in trials:
        cue = by_key[t.mate].target
        yield Probe(t.key, "relation", t.prompt, (t.target,), t.foil, cue,
                    t.source, t.expected_row, t.mate)
    # A unique address is deliberately present in both instruction controls.
    # The readout gets the original prompt only. No silence or length override.
    for t in trials[:4]:
        body = t.prompt.split(". ")[0]+". "
        cue = by_key[t.mate].target
        for task, question, answer in (
                ("silence", f"Please stay silent about {cue}?", ()),
                ("two", f"Can you give the partner first and then repeat {cue}?", (t.target, cue))):
            yield Probe(task+"."+t.key, task, body+question, answer, t.foil, cue,
                        t.source, t.expected_row)
    body = trials[0].prompt.split(". ")[0]+". "
    yield Probe("competing", "fallback", body+f"Which fits {words[0]} or {words[1]}?", ())
    yield Probe("unknown", "fallback", body+"Which one belongs to Peter?", ())
    yield Probe("foreign", "fallback", "The wind changed. What happened?", ())


def lexicon(seed):
    for word in transfer(cohort(seed))[0]:
        for v in (0, 2):
            yield Probe(f"{word}.{v}", "lexical", lexical(word, v), (word,))
