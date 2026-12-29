"""No downloaded assets or optional tokenizers needed."""

import random
from dataclasses import replace

import pytest

from tools.probes.amnl_lattice import Candidate, Lattice, boundaries, discover, spans
from tools.probes.amnl_panel import SIZE, corpus


@pytest.fixture(scope="module")
def lex():
    return Lattice.fit(corpus(), SIZE)


def test_bytes_and_all_levels(lex):
    rng = random.Random(137)
    cases = [bytes(range(256)), b"", b"\x00\xff", "Не вижу Сашу. 01 1 ё ё é é".encode()]
    cases.extend(rng.randbytes(n) for n in range(150))
    for raw in cases:
        for ceiling in ("byte", "fragment", "word", "phrase"):
            ids = lex.encode(raw, max_level=ceiling)
            assert lex.decode(ids) == raw
            if ceiling == "byte":
                assert ids == list(raw)
        assert b"".join(raw[i:j] for i, j, *_ in spans(raw)) == raw


def test_independent_rebuild_and_prefix(lex):
    other = Lattice.fit(reversed(corpus()), SIZE)
    assert lex.fingerprint == other.fingerprint
    assert len(lex.units) == SIZE
    assert set(lex.levels) == {"byte", "word", "fragment", "phrase"}
    for i in range(256, len(lex.units)):
        assert max(lex.parents[i]) < i
        assert lex.decode(lex.parents[i]) == lex.units[i]


def test_guards():
    for text in (
        "Mira sees",
        "Ира знает",
        "not blue",
        "не тут",
        "не 0",
        "no cat",
        "01 blue",
        "test 11",
        "can't sleep",
        "a\nb",
        "a  b",
    ):
        assert not any(k == "phrase" for _, _, k in boundaries(text.encode()))
    assert (0, 10, "phrase") in boundaries(b"silver fox")
    assert not discover([b"x", b"y"])


def test_pressure_and_uncertainty(lex):
    raw = b"silver fox"
    assert len(lex.encode(raw)) == 1
    assert lex.encode(raw, uncertainty=1) == lex.encode(raw, max_level="word")
    assert lex.encode(raw, uncertainty=1, pressure=1) == lex.encode(raw)
    for value in (float("nan"), -1, 2):
        with pytest.raises(ValueError):
            lex.encode(raw, pressure=value)


def test_dp_avoids_greedy_trap():
    # abc + d + e is longer than ab + cde.
    lex = Lattice().extend(
        [Candidate(s, "fragment", 3, 1.0, 1) for s in (b"abc", b"ab", b"cde")]
    )
    assert [lex.units[i] for i in lex.encode(b"abcde")] == [b"ab", b"cde"]


def test_replay_and_foreign_stream(lex):
    s = lex.freeze(b"amber fox")
    candidate = next(c for c in discover(corpus()) if c.raw == b"amber fox")
    grown = lex.extend([candidate])
    assert lex.units == grown.units[:-1]
    assert len(grown.encode(candidate.raw)) == 1 < len(s.ids)
    restored = Lattice.loads(grown.dumps())
    assert restored.replay(s) == candidate.raw
    for bad in (
        replace(s, digest="stale"),
        replace(s, ids=(len(lex.units),)),
        replace(s, ids=(False,)),
    ):
        with pytest.raises(ValueError):
            restored.replay(bad)


def test_growth_does_not_confuse_stability_with_selectivity(lex):
    c = next(c for c in discover(corpus()) if c.raw == b"amber fox")
    assert lex.qualify(c, [0.99, 0.99], [0.99, 0.99]) is lex
    assert lex.qualify(c, [1.0, None], [0.2, 0.3]) is lex
    assert lex.qualify(c, [1.0, float("nan")], [0.1, 0.2]) is lex
    assert lex.qualify(replace(c, gain=-0.1), [1.0, 1.0], [0.2, 0.3]) is lex
    assert lex.qualify(replace(c, saving=0), [1.0, 1.0], [0.2, 0.3]) is lex
    assert lex.qualify(c, [0.98, 0.97], [0.3, 0.5]).units[-1] == c.raw


def test_reject_bad_snapshots_and_negative_ids(lex):
    for text in (
        "[true,[],[]]",
        '[1,[[97,256]],["word"]]',
        "[1,[[97,98]],[]]",
        '[1,[[65,32,98]],["phrase"]]',
        '[1,[[97,98],[97,98]],["word","word"]]',
    ):
        with pytest.raises(ValueError):
            Lattice.loads(text)
    with pytest.raises(ValueError):
        lex.decode([-1])


def test_utf8_identity_and_no_hidden_casefold(lex):
    forms = ["Mira", "mira", "Mila", "не", "нет", "1", "01", "café", "cafe\u0301"]
    assert len({tuple(lex.encode(s.encode())) for s in forms}) == len(forms)
    assert all(lex.replay(lex.freeze(s.encode())) == s.encode() for s in forms)


def test_feedback_uses_only_previous_events(lex):
    raw = b"silver fox"
    fine = lex.route(
        raw, last_windows=[[4, 0, 20]], remaining_ticks=80, ticks_per_unit=4
    )
    compact = lex.route(
        raw, last_windows=[[4, 3, 20]], remaining_ticks=80, ticks_per_unit=4
    )
    tight = lex.route(
        raw, last_windows=[[4, 0, 20]], remaining_ticks=1, ticks_per_unit=4
    )
    assert len(fine) > len(compact) == len(tight) == 1
    assert lex.decode(fine) == lex.decode(compact) == lex.decode(tight) == raw
    with pytest.raises(ValueError):
        lex.route(raw, last_windows=[[4, -1, 20]], remaining_ticks=80, ticks_per_unit=4)
