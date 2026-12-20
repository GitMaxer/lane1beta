"""Supervised detail-suffix examples for send/receive role descriptions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from voice_partner_length import STUDY, scene, views
from voice_partner_vocab import NAMES
from voice_focus_bench import EVENTS

EXTRA_EDGES = ((0, 8), (1, 9))  # Alice–Jack and Bob–Rose
OBJECTS = ("book", "hat", "map", "pen")
TIMES = ("Today", "Yesterday")


def _detail_answer(sender, receiver, thing, when, focus):
    day = when.lower()
    if focus == "sent":
        return f"{sender} sent the {thing} to {receiver} {day}."
    return f"{receiver} got the {thing} from {sender} {day}."


def lessons():
    """Yield 40 (prompt, answer) pairs, balanced across role and surface form."""
    edges = STUDY + EXTRA_EDGES
    rows = []
    # A 20-event cyclic schedule makes every object appear five times, with
    # each object crossed with both times and both voices at least twice.
    schedule = (
        ("book", "Today", False), ("book", "Yesterday", True),
        ("book", "Today", True), ("book", "Yesterday", False),
        ("book", "Today", False),
        ("hat", "Today", True), ("hat", "Yesterday", False),
        ("hat", "Today", False), ("hat", "Yesterday", True),
        ("hat", "Yesterday", True),
        ("map", "Today", False), ("map", "Yesterday", True),
        ("map", "Today", True), ("map", "Yesterday", False),
        ("map", "Yesterday", False),
        ("pen", "Today", True), ("pen", "Yesterday", False),
        ("pen", "Today", False), ("pen", "Yesterday", True),
        ("pen", "Today", True),
    )
    for edge_i, (left, right) in enumerate(edges):
        for direction in (0, 1):
            sender_i, receiver_i = (left, right) if direction == 0 else (right, left)
            sender, receiver = NAMES[sender_i], NAMES[receiver_i]
            thing, when, inverse = schedule[edge_i * 2 + direction]
            for focus_i, (prompt, _) in enumerate(
                    views(sender, receiver, thing, when, inverse)):
                focus = "sent" if focus_i == 0 else "received"
                rows.append((prompt + " Give details.",
                             _detail_answer(sender, receiver, thing, when, focus)))
    yield from rows


def evaluation():
    """Yield 32 held-out detail questions in forward and reverse order."""
    rows = []
    for event_i, (sender, receiver, base_thing, base_when, inverse) in enumerate(EVENTS):
        # Two objects crossed with both times; grammatical voice stays fixed per scene.
        for variation in range(4):
            thing = OBJECTS[(event_i + variation // 2) % len(OBJECTS)]
            when = TIMES[variation % 2]
            prompts = views(sender, receiver, thing, when, inverse)
            for focus_i, (prompt, _) in enumerate(prompts):
                focus = "sent" if focus_i == 0 else "received"
                rows.append((prompt + " Give details.",
                             _detail_answer(sender, receiver, thing, when, focus)))
    yield "forward_0", rows
    yield "reverse_0", rows[::-1]


def calibration():
    """Return eight input-only plain/detailed prompt pairs on one lesson edge."""
    sender, receiver = NAMES[STUDY[0][0]], NAMES[STUDY[0][1]]
    result = []
    for when in TIMES:
        for thing in OBJECTS:
            plain = views(sender, receiver, thing, when, False)[0][0]
            result.append((plain, plain + " Give details."))
    return result
