"""Correctness of the tiny reference experiment, not statistical evidence."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "probes"))
import amnl_intrinsic_pilot as pilot


def test_reference_bpe_has_ordered_merges_and_lossless_bytes():
    lex, rules = pilot.train_bpe(pilot.TRAIN)
    assert len(lex.units) == 272 and len(rules) == 16
    cases = pilot.HELDOUT + [bytes(range(256)), b"", b"ab\xffab"]
    for raw in cases:
        assert lex.decode(pilot.encode_bpe(raw, rules)) == raw


def test_both_trainers_are_deterministic_and_size_matched():
    bpe, rules = pilot.train_bpe(pilot.TRAIN)
    again, other_rules = pilot.train_bpe(pilot.TRAIN)
    amnl = pilot.train_amnl(pilot.TRAIN)
    assert bpe.dumps() == again.dumps() and rules == other_rules
    assert amnl.dumps() == pilot.train_amnl(pilot.TRAIN).dumps()
    assert len(bpe.units) == len(amnl.units) == 272


if __name__ == "__main__":
    tests = [fn for name, fn in globals().copy().items() if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
