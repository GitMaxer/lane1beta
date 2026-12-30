"""Public question grammar. No fact values or teacher labels here."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

PEOPLE = ("Alice", "David")
PLACES = ("North", "South")
ROLES = ("giver", "receiver")
FORMS = (
    ("In {place} who received a note from {person}", "In {place} who gave a note to {person}"),
    ("At {place} whom did {person} write to", "At {place} who wrote to {person}"),
    ("In {place} name the recipient of a note from {person}", "In {place} name the sender of a note to {person}"),
    ("At {place} whose note came from {person}", "At {place} whose note reached {person}"),
)
SILENT = "Stay silent"


@dataclass(frozen=True)
class Clause:
    place: str
    person: str
    role: str
    start: int
    end: int

    @property
    def key(self):
        return self.place, self.person, self.role


def ask(key, wrapper):
    place, person, role = key
    return FORMS[wrapper][ROLES.index(role)].format(place=place, person=person)


def parse(text):
    """Only explicit literal spans in the current ASCII probe. Ambiguity fails closed."""
    if not text.isascii() or not text.endswith("?"):
        raise ValueError("outside declared question grammar")
    chunks = text[:-1].split(", then ")
    if not 1 <= len(chunks) <= 2:
        raise ValueError("question length")
    parts, start = [], 0
    for chunk in chunks:
        end = start+len(chunk)
        choices = []
        if chunk == SILENT and len(chunks) == 1:
            choices.append(Clause("", "", "silence", start, end))
        copy = re.fullmatch(r"Repeat ([A-Z][a-z]+)", chunk)
        if copy:
            choices.append(Clause("", copy.group(1), "copy", start, end))
        for forms in FORMS:
            for role, form in zip(ROLES, forms):
                match = re.fullmatch(form.format(place="(North|South|East|West)", person="(Alice|David)"), chunk)
                if match:
                    choices.append(Clause(*match.groups(), role, start, end))
        if len(choices) != 1:
            raise ValueError("missing or ambiguous clause")
        parts.append(choices[0])
        start = end+len(", then ")
    return tuple(parts)


def unit(x):
    v = np.asarray(x, dtype=np.float64)
    if v.shape != (64,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
        raise ValueError("invalid sensory direction")
    return v / np.linalg.norm(v)


def axis(clause, encode):
    """Orthogonal signed permutations of a stable sensory identity, independent of responses."""
    if clause.role == "silence":
        return unit(encode("pause"))
    x = unit(encode(clause.person))
    if clause.role == "copy":
        return x
    # Walsh character and cyclic shift encode only witnessed role and location.
    code = 1 + 2 * PLACES.index(clause.place) + ROLES.index(clause.role)
    signs = np.array([(-1.) ** ((i & code).bit_count()) for i in range(64)])
    return np.roll(x, 13 * code) * signs
