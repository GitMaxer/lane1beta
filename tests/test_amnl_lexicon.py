import json
import random
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "probes"))
from amnl_lexicon import Evidence, Lexicon, promote, rank_candidates


@contextmanager
def raises(error):
    try:
        yield
    except error:
        return
    raise AssertionError(f"expected {error}")


def test_lossless_arbitrary_bytes_and_unicode():
    lex = Lexicon()
    lex.add(list("ёж".encode()))
    rng = random.Random(12)
    cases = [b"", bytes(range(256)), "ёж ёж\0ё e\u0301 é".encode()]
    cases += [rng.randbytes(n) for n in range(80)]
    for raw in cases:
        ids = lex.encode(raw)
        assert lex.decode(ids) == raw
        assert bytes(lex.byte_ids(ids)) == raw


def test_snapshot_is_append_only_and_old_streams_survive():
    lex = Lexicon()
    first = lex.add(list(b"alice"))
    old = lex.dumps()
    stream = lex.encode(b"alice met alicia")
    lex.add(list(b"alicia"))
    restored = Lexicon.loads(lex.dumps())
    assert first == 256
    assert restored.units[:257] == Lexicon.loads(old).units
    assert restored.decode(stream) == b"alice met alicia"
    assert restored.byte_ids(restored.encode(b"alice met alicia")) == list(b"alice met alicia")


def test_levels_and_segmentation_are_explicit():
    lex = Lexicon()
    stem = lex.add(list(b"play"))
    word = lex.add([stem, *b"er"])
    phrase = lex.add([word, *b" two"])
    assert lex.encode(b"player two") == [phrase]
    assert lex.encode(b"player two", composites=False) == list(b"player two")
    assert lex.parents[phrase][0] == word


def test_distinct_bytes_do_not_collapse():
    lex = Lexicon()
    strings = ["Ann", "Anna", "ann", "не", "нет", "1", "01", "é", "e\u0301"]
    assert len({tuple(lex.encode(s.encode())) for s in strings}) == len(strings)
    assert all(lex.decode(lex.encode(s.encode())) == s.encode() for s in strings)


def test_candidate_discovery_is_document_bounded_and_deterministic():
    assert rank_candidates([b"ab", b"cd"], min_count=2) == []
    assert rank_candidates([b"abab"], max_bytes=2) == [(b"ab", 2)]
    assert rank_candidates([b"abab"]) == rank_candidates([b"abab"])


def test_promotion_requires_real_evidence_fields():
    lex = Lexicon()
    assert promote(lex, b"cat", Evidence(4, .5, 1)) is None
    assert promote(lex, b"cat", Evidence(4, .9, -.1)) is None
    i = promote(lex, b"cat", Evidence(4, .9, .1))
    assert i == promote(lex, b"cat", Evidence(4, .9, .1))
    with raises(ValueError):
        promote(lex, b"dog", Evidence(3, float("nan"), 1))


def test_reject_invalid_snapshot_and_ids():
    lex = Lexicon()
    for snapshot in ['{}', '{"format":1,"parents":[[0,256]]}', '{"format":1,"parents":[[0,1],[0,1]]}', '{"format":true,"parents":[]}']:
        with raises((ValueError, TypeError)):
            Lexicon.loads(snapshot)
    for ids in [[-1], [True], [256]]:
        with raises(ValueError):
            lex.decode(ids)
    assert json.loads(lex.dumps())["parents"] == []


if __name__ == "__main__":
    tests = [fn for name, fn in globals().copy().items() if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
