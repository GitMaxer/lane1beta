"""Frozen shuffled transcript and matched synthetic interventions. No Flat imports."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
EPISODES = ROOT / "reports/research/episodic_memory"
PINS = {
    71: "61c7cc0e04b47e2f9da852e504704422daacf384b0dcb5d61cd11d363fdf6824",
    83: "cbe66e34d516a470faa5a810af210a4bd60e9e13e368e6d031e434a71c25a8ad",
}
ORIGINAL = ("cloth", "bead", "lantern", "basket")
EXTRA = ("stone", "coin", "rope", "crown", "mirror", "bell", "brush", "plate",
         "leaf", "button", "wheel", "card")
MODS = ("", "actually ", "certainly ", "probably ")
# Carry over the inventory order used by stream_ab.script, without signed labels.
EXPRESSIONS = ("not", "really", "never", "indeed", "anything but", "nothing but",
               "far from", "clearly", "dax", "wug", "by no means", "by all means")
COLORS = ("orange", "purple")
ROLL = ("old/A", "old/B", "split/A", "split/B", "more/A", "more/B", "flip/B")


def original(seed):
    raw = (EPISODES / f"seed{seed}" / "learning.jsonl").read_bytes()
    if sha256(raw).hexdigest() != PINS[seed]:
        raise ValueError("Archived training evidence changed")
    stages = {r["stage"]: r for r in map(json.loads, raw.splitlines())}
    clean, shuffled = stages["original/B"], stages["random/B"]
    pairs = {w["claim"]: w["fact"] for w in clean["batches"][0]["writes"]}
    return clean["units"], pairs, shuffled["order"]


def _flip(text):
    return text.rsplit(" ", 1)[0] + " " + COLORS[1 - COLORS.index(text.split()[-1][:-1])] + "."


def corpus(seed, *, draw=None):
    """The paired indices below remain inside the generator and the auditor."""
    base, pairs, order = original(seed)
    rng = random.Random(seed if draw is None else draw)
    if draw is not None:
        rng.shuffle(order)
    split = base.copy()
    extra, added = [], {}
    for h, noun in enumerate(ORIGINAL):
        by_phrase = {}
        for a, b in pairs.items():
            text = base[a-1]
            if text.split()[1] == noun:
                phrase = text.removeprefix(f"The {noun} is {MODS[h]}").rsplit(" ", 1)[0]
                by_phrase[phrase] = a, b
        if set(by_phrase) != set(EXPRESSIONS):
            raise ValueError("Operator inventory drift")
        slots = list(EXPRESSIONS)
        rng.shuffle(slots)
        for i, phrase in enumerate(slots):
            a, b = by_phrase[phrase]
            group = i // 4
            replacement = (noun, EXTRA[h], EXTRA[h+4])[group]
            for j in (a, b):
                split[j-1] = base[j-1].replace("The "+noun+" ", "The "+replacement+" ", 1)
            owner = EXTRA[3*h + group]
            added[len(base)+len(extra)+1] = len(base)+len(extra)+2
            extra.extend(base[j-1].replace("The "+noun+" ", "The "+owner+" ", 1)
                         for j in (a, b))

    def mix(units, links, indexes):
        position = {i: k for k, i in enumerate(indexes, 1)}
        return [units[i-1] for i in indexes], {position[a]: position[b] for a, b in links.items()}

    yield "old", *mix(base, pairs, order)
    yield "split", *mix(split, pairs, order)
    # Retain the original shuffled text as a subsequence. Randomly interleave
    # another 48 unordered pairs. No markers indicate where they came from.
    # Randomly exchange the two colors together, preserving each local sign.
    for j in range(0, len(extra), 2):
        if rng.getrandbits(1):
            extra[j:j+2] = [_flip(t) for t in extra[j:j+2]]
    values = base + extra
    links = pairs | added
    indices = list(range(len(base)+1, len(values)+1)) + [0]*len(base)
    rng.shuffle(indices)
    source = iter(order)
    combined = [i or next(source) for i in indices]
    yield "more", *mix(values, links, combined)
    # Change just the new plain facts. The old bag itself allows both worlds.
    flipped = values.copy()
    for b in added.values():
        flipped[b-1] = _flip(flipped[b-1])
    yield "flip", *mix(flipped, links, combined)
    broken = values.copy()
    b = next(iter(added.values()))
    broken[b-1] = _flip(broken[b-1])
    yield "broken", *mix(broken, links, combined)
    duplicated = base + base
    indices = list(range(1, len(duplicated)+1))
    rng.shuffle(indices)
    yield "repeat", *mix(duplicated, pairs | {a+len(base): b+len(base)
                                               for a, b in pairs.items()}, indices)
