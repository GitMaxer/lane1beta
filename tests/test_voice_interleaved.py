"""Contracts for interleaved, role-balanced voice event histories."""

import re

from tools.voice_interleaved import schedules


NAMES = {"Alice", "Bob", "Carol", "David"}
QUESTION_RE = re.compile(
    r"^(Who gave the|Who received the|Who handed over the|Who got the) "
    r"(?P<object>.+)\?$"
)
FORMS = {
    "Who gave the": ("giver", "canonical"),
    "Who received the": ("receiver", "canonical"),
    "Who handed over the": ("giver", "variant"),
    "Who got the": ("receiver", "variant"),
}


def _event_parts(event):
    patterns = {
        "direct": r"(?P<giver>\w+) gave (?P<receiver>\w+) a (?P<object>\w+)\.",
        "inverse": r"(?P<receiver>\w+) received a (?P<object>\w+) from (?P<giver>\w+)\.",
    }
    for form, pattern in patterns.items():
        match = re.fullmatch(r"(Today|Yesterday) " + pattern, event)
        if match:
            return dict(form=form, **match.groupdict())
    raise AssertionError(f"unexpected event sentence: {event!r}")


def test_schedules_have_two_continuous_sixteen_question_histories():
    result = schedules()
    assert isinstance(result, list)
    assert len(result) == 2
    assert all(isinstance(history, list) and len(history) == 16 for history in result)
    assert all(all(isinstance(row, dict) for row in history) for history in result)


def test_rows_are_well_formed_and_answers_follow_question_semantics():
    expected_keys = {
        "prompt", "expected", "event", "role", "wording", "form", "object",
        "giver", "receiver",
    }
    for history in schedules():
        for row in history:
            assert set(row) == expected_keys
            assert isinstance(row["event"], str) and row["event"].endswith(".")
            parts = _event_parts(row["event"])
            assert parts["giver"] == row["giver"]
            assert parts["receiver"] == row["receiver"]
            assert parts["object"] == row["object"]
            assert row["giver"] in NAMES and row["receiver"] in NAMES
            assert row["giver"] != row["receiver"]
            assert row["object"].casefold() not in {"book", "gift", "letter"}
            prompt = row["prompt"]
            assert prompt.startswith(row["event"] + " ")
            match = QUESTION_RE.fullmatch(prompt[len(row["event"]) + 1:])
            assert match, f"unexpected prompt question: {prompt!r}"
            role, wording = FORMS[match.group(1)]
            assert match.group("object") == row["object"]
            assert (row["role"], row["form"], row["wording"]) == (role, parts["form"], wording)
            assert row["expected"] == row[role] + "."


def test_each_history_has_four_events_and_interleaves_distinct_events():
    for history in schedules():
        events = [row["event"] for row in history]
        assert len(set(events)) == 4
        assert all(events.count(event) == 4 for event in set(events))
        assert len({row["object"] for row in history}) == 2
        assert all(len({row["event"] for row in history[start:start + 4]}) == 4
                   for start in range(0, 16, 4))


def test_each_block_balances_wording_and_role_and_event_pairs_cover_each():
    for history in schedules():
        for start in range(0, 16, 4):
            block = history[start:start + 4]
            assert {wording: sum(row["wording"] == wording for row in block)
                    for wording in ("canonical", "variant")} == {"canonical": 2, "variant": 2}
            assert {role: sum(row["role"] == role for row in block)
                    for role in ("giver", "receiver")} == {"giver": 2, "receiver": 2}
        for event in {row["event"] for row in history}:
            rows = [row for row in history if row["event"] == event]
            assert len({(row["role"], row["wording"]) for row in rows}) == 4


def test_all_eight_events_balance_each_name_as_giver_and_receiver():
    rows = [row for history in schedules() for row in history]
    events = {row["event"] for row in rows}
    assert len(events) == 8
    for name in NAMES:
        assert len({r["event"] for r in rows if r["giver"] == name}) == 2
        assert len({r["event"] for r in rows if r["receiver"] == name}) == 2
    for event in events:
        assert len({r["form"] for r in rows if r["event"] == event}) == 1
    assert sum(r["form"]=="direct" for r in rows)==16
