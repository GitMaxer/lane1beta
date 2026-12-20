"""Independent role-focus probes for held-out send relations.

This module supplies four events x active/passive voice x Who sent/received.
It contains evaluation prompts only; it adds no teaching examples.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.resolve()))
from voice_partner_length import views
from voice_partner_vocab import NAMES

# No unordered pair from the paired calibration tapes. The evaluation runner
# verifies this separately against both seeds' actual teaching receipts.
EVENTS = (
    ("John", "Tom", "ring", "Today", False),
    ("Lisa", "Mary", "plate", "Yesterday", True),
    ("Tom", "David", "box", "Today", True),
    ("Rose", "Jack", "card", "Yesterday", False),
)


def _check_events():
    if len(EVENTS) != 4:
        raise ValueError("Expected four events")
    allowed = set(NAMES)
    for sender, receiver, thing, when, inverse in EVENTS:
        if sender not in allowed or receiver not in allowed or sender == receiver:
            raise ValueError("Invalid participants")
        if not thing.isalpha() or len(thing.split()) != 1:
            raise ValueError("Expected a single word")
        if when not in ("Today", "Yesterday") or not isinstance(inverse, bool):
            raise ValueError("Invalid event form")


def evaluation():
    """Yield opposite orderings of the same sixteen prompt/answer pairs.

    Alternating question focus prevents long runs of identical question forms.
    Event polarity alternates independently; each prompt pair shares one scene.
    """
    _check_events()
    rows = []
    for i, (sender, receiver, thing, when, inverse) in enumerate(EVENTS):
        pair = views(sender, receiver, thing, when, inverse)
        # API order is sent then received; interleave those foci across events.
        rows.extend(pair if i % 2 == 0 else pair[::-1])
        # A second matched probe in the other grammatical voice preserves the
        # same event and answer roles while changing only scene realization.
        rows.extend(views(sender, receiver, thing, when, not inverse))
    if len(rows) != 16:
        raise ValueError("Expected 16 evaluation questions")
    yield "forward_0", rows
    yield "reverse_0", rows[::-1]


def paired_roles():
    """Return per-event matched sent/received prompts for role-wise diagnosis.

    Uses the same prompt/answer tuple API as voice_partner_length.views.
    Answers are semantic role references; no model calls or training data.
    """
    _check_events()
    return {
        f"event_{i}": {
            "sent": views(a, b, obj, when, False)[0],
            "received": views(a, b, obj, when, False)[1],
            "sent_passive": views(a, b, obj, when, True)[0],
            "received_passive": views(a, b, obj, when, True)[1],
        }
        for i, (a, b, obj, when, inverse) in enumerate(EVENTS)
    }


LIMITATIONS = (
    "Four events are a small diagnostic, not a population estimate.",
    "Names and object words are familiar; only the directed relations are held out.",
    "Passive/active phrasing and role-focus effects are not independently randomized.",
)
