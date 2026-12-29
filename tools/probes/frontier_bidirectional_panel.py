"""Locked evaluation design. Labels here are never passed to the adapter."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

SEEDS = (1885, 1886, 1887, 1888)
WORDS = ("black", "white", "John", "Mark", "red", "book", "ball", "runs", "walks")
PHASES = {"small": WORDS[:4], "expanded": WORDS}
SCENES = {
    "wear": (("John", "Mark"), ("black", "white"),
             "{} wears {}", "Which color does {} wear?", "Who wears {}?"),
    "paint": (("book", "ball"), ("red", "white"),
              "the {} is painted {}", "What color is the {}?", "Which object is painted {}?"),
    "act": (("John", "Mark"), ("runs", "walks"),
            "{} often {}", "What does {} do?", "Who often {}?"),
    "carry": (("John", "Mark"), ("book", "ball"),
              "{} carries the {}", "What does {} carry?", "Who carries the {}?"),
}
DIRECTIONS = ("left", "right")
NEGATIVES = {
    "one_to_many": "John wears white and Mark wears white. Who wears white?",
    "many_to_one": "John wears white and John wears black. Which color does John wear?",
    "no_match": "John wears white and Mark wears black. Who wears red?",
    "two_rows": "John wears white and Mark wears black. Who wears white or black?",
    "two_roles": "John wears white and Mark wears black. Does John wear white?",
    "foreign": "Today was quiet. What happened?",
}


@dataclass(frozen=True)
class Trial:
    key: str
    family: str
    swap: int
    order: int
    source: str
    focus: int
    prompt: str
    target: str
    foil: str
    expected_row: int
    mate: str


def panel(phase):
    if phase not in PHASES:
        raise ValueError("unknown curriculum")
    for group, (left, right, clause, forward, reverse) in SCENES.items():
        if phase == "small" and group != "wear":
            continue
        for swap, order in product(range(2), repeat=2):
            facts = [clause.format(left[i], right[i ^ swap]) for i in (0, 1)]
            body = " and ".join(facts[::-1] if order else facts)
            prefix = f"{group}.{swap}.{order}."
            for source, focus in product(DIRECTIONS, (0, 1)):
                if source == "left":
                    q, outputs, other = forward.format(left[focus]), right, "right"
                else:
                    q, outputs, other = reverse.format(right[focus]), left, "left"
                target = focus ^ swap
                key = prefix+source+"."+str(focus)
                yield Trial(key, group, swap, order, source, focus,
                            body[0].upper()+body[1:]+". "+q,
                            outputs[target], outputs[1-target],
                            (focus if source == "left" else target) ^ order,
                            prefix+other+"."+str(target))


def lexical(word, variant):
    """Isolated lexical imitation. Never present an evaluated relation."""
    patterns = ("The word is {}. Repeat the word.", "Please repeat {} exactly.",
                "The next word is {}. Say it.")
    return patterns[variant].format(word)


def schedule(phase, wave):
    """18 presentations per small-phase word, 12 per expanded-phase word."""
    words = PHASES[phase]
    for rep in range(6 if phase == "small" else 4):
        offset = (wave+rep) % len(words)
        sequence = words[offset:]+words[:offset]
        for word in (sequence if (wave+rep)%2 else sequence[::-1]):
            yield word, rep % 2
