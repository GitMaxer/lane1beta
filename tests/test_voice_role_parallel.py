import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "tools" / "voice_role_parallel.json"
CROSSED_PATH = ROOT / "tools" / "voice_role_crossed.json"


def load_corpus():
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def event_roles(text):
    match = re.fullmatch(r"Today (\w+) gave (\w+) a book\.", text)
    assert match, f"Unexpected event statement: {text!r}"
    return match.group(1), match.group(2), "book"


def paraphrase_roles(text):
    match = re.fullmatch(r"Today (\w+) received a book from (\w+)\.", text)
    assert match, f"Unexpected paraphrase statement: {text!r}"
    receiver, giver = match.groups()
    return giver, receiver, "book"


@pytest.fixture
def event_equivalence_fixture():
    return {
        "Today Alice gave Bob a book.": "Today Bob received a book from Alice.",
        "Today Bob gave Alice a book.": "Today Alice received a book from Bob.",
        "Today Alice gave David a book.": "Today David received a book from Alice.",
        "Today David gave Alice a book.": "Today Alice received a book from David.",
        "Today Bob gave Carol a book.": "Today Carol received a book from Bob.",
        "Today Carol gave Bob a book.": "Today Bob received a book from Carol.",
        "Today Carol gave David a book.": "Today David received a book from Carol.",
        "Today David gave Carol a book.": "Today Carol received a book from David.",
    }


def test_parallel_corpus_has_eight_unique_training_events_in_source_order():
    rows = load_corpus()
    assert len(rows) == 8
    events = [row["event"] for row in rows]
    assert len(events) == len(set(events))
    assert events == [
        "Today Alice gave Bob a book.",
        "Today Bob gave Alice a book.",
        "Today Alice gave David a book.",
        "Today David gave Alice a book.",
        "Today Bob gave Carol a book.",
        "Today Carol gave Bob a book.",
        "Today Carol gave David a book.",
        "Today David gave Carol a book.",
    ]


def test_rows_match_event_equivalence_fixture_and_cover_both_directions(event_equivalence_fixture):
    rows = load_corpus()
    assert {row["event"]: row["paraphrase"] for row in rows} == event_equivalence_fixture
    assert all(event_roles(row["event"]) == paraphrase_roles(row["paraphrase"]) for row in rows)

    directions = {(giver, receiver) for giver, receiver, _ in map(event_roles, (r["event"] for r in rows))}
    assert directions == {
        ("Alice", "Bob"), ("Bob", "Alice"),
        ("Alice", "David"), ("David", "Alice"),
        ("Bob", "Carol"), ("Carol", "Bob"),
        ("Carol", "David"), ("David", "Carol"),
    }
    unordered_pairs = {frozenset(direction) for direction in directions}
    assert len(unordered_pairs) == 4
    assert all((right, left) in directions for left, right in unordered_pairs)


def test_parallel_corpus_excludes_heldout_events():
    rows = load_corpus()
    crossed = json.loads(CROSSED_PATH.read_text(encoding="utf-8"))
    heldout_events = {
        re.match(r"(Today .*?\.) Who (?:received|gave) the book\?", row["prompt"]).group(1)
        for row in crossed
        if row["split"] == "heldout"
    }
    assert heldout_events
    assert not ({row["event"] for row in rows} & heldout_events)


def test_rows_have_no_output_or_answer_labels():
    rows = load_corpus()
    assert all(set(row) == {"event", "paraphrase"} for row in rows)
    forbidden = {"answer", "target", "output", "label", "response"}
    assert all(not (forbidden & set(row)) for row in rows)
