"""Finite unigram probabilities, deterministic EM and byte fallback."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'probes'))
import amnl_unigram_reference as uni
from amnl_intrinsic_pilot import TRAIN


def test_unigram_training_roundtrip_and_probability_normalization():
    lex, logp = uni.train(TRAIN)
    other, other_logp = uni.train(TRAIN)
    assert len(lex.units) == 272
    assert lex.dumps() == other.dumps() and logp == other_logp
    assert abs(sum(math.exp(p) for p in logp) - 1.0) < 1e-10
    for raw in TRAIN + [bytes(range(256)), b'\xffunknown\x00', b'']:
        assert lex.decode(uni.encode(raw, lex, logp)) == raw


def test_viterbi_prefers_high_probability_composite():
    from amnl_lexicon import Lexicon
    lex = Lexicon()
    i = lex.add(list(b'abc'))
    logp = [-10.0] * len(lex.units)
    logp[i] = -1.0
    assert uni.encode(b'abc', lex, logp) == [i]


if __name__ == '__main__':
    tests = [fn for name, fn in globals().copy().items() if name.startswith('test_')]
    for test in tests:
        test()
    print(f'{len(tests)} tests passed')
