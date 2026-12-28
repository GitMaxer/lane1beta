"""State restoration at relative-clause boundaries and follow-up evidence."""
import json

import pytest

from tools.probes.audit_resume import REPORT, audit, check_trace
from ziwago.cognition.language.signed import scope_trace


def test_restore_outer_head_on_exit_without_leaking_into_next_clause():
    words = "x is near y , which is not p , and is q and z is r".split()
    positions = [0,2,3,5,8,12,14,16]
    heads = [1.,0.,0.,1.,0.,0.,1.,0.]
    old = scope_trace(words, positions)
    new = scope_trace(words, positions, heads=heads)
    assert old[4] == new[4] == (-1,2,1)
    assert old[5] == (1,None,0)
    assert new[5] == (1,0,0)
    assert new[7] == (1,None,0)
    assert scope_trace(words, positions, heads=[0.6]+heads[1:])[5] == (1,None,0)


def test_period_ends_active_anchor():
    words = "x is p . y that is q , r".split()
    pos = [0,2,4,7,9]
    events = scope_trace(words,pos,heads=[1,0,0,0,0])
    assert events[-2:] == [(1,2,1),(1,None,0)]
    with pytest.raises(ValueError):
        scope_trace(words,pos,heads=[1])


@pytest.fixture
def events():
    return [json.loads(line) for line in (REPORT/"seed71"/"trace.jsonl").read_bytes().splitlines()]


def test_owner_cannot_silently_disappear(events):
    key = "comma-0-0-0"
    c = next(e for e in events[0]["cases"] if e["key"] == key)
    t = next(e["row"]["successor_trace"] for e in events if e["kind"] == "free"
             and e["stage"] == "F" and e["row"]["case_id"] == key)
    check_trace(t,c,"F")
    t["signed"]["readings"][-1]["scope"] = None
    with pytest.raises(ValueError,match="scope"):
        check_trace(t,c,"F")


@pytest.mark.parametrize("part,reason", [
    ("header","Different start"),("transfer","Panel changed"),("restore","rollback"),
    ("source","Live source"), ("loss","Missing follow-up"),
])
def test_bad_follow_up(events,tmp_path,part,reason):
    if part == "header":
        events[0]["projector"] = "bad"
    elif part == "transfer":
        events[0]["cases"][-1]["prompt"] += "?"
    elif part == "restore":
        events[-1]["restored"] = "bad"
    elif part == "source":
        events[0]["source"]["runtime_source_sha256"] = "bad"
    else:
        missing = events.pop(-3)
        for e in events[-2:]:
            e["ticks"] -= missing["row"]["physical_ticks"]
    (tmp_path/"trace.jsonl").write_text("\n".join(map(json.dumps,events)), encoding="utf-8")
    with pytest.raises(ValueError,match=reason):
        audit(tmp_path)
