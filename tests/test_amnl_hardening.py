"""Detached AMNL boundary regressions. No native input/target IDs."""
import hashlib
import pytest
from tools.probes.amnl_lexicon import Evidence, Lexicon, promote
from tools.probes.amnl_lattice import Candidate, Lattice, discover
from tools.probes.amnl_panel import corpus


def test_invalid_promotion_thresholds_and_evidence_are_atomic():
    bad = (
        dict(min_occurrences=-1), dict(min_occurrences=True), dict(min_occurrences=1),
        dict(min_stability=float("nan")), dict(min_stability=float("inf")),
        dict(min_stability=True), dict(min_stability=-.1),
        dict(min_gain=float("nan")), dict(min_gain=float("inf")),
        dict(min_gain=-1), dict(min_gain=True), dict(min_gain=10**1000),
    )
    for kwargs in bad:
        lex = Lexicon()
        before = lex.dumps()
        with pytest.raises(ValueError):
            promote(lex, b"bad", Evidence(0, 0., -9.), **kwargs)
        assert lex.dumps() == before
    for evidence in (Evidence(5, True, .1), Evidence(5, .9, True),
                     Evidence(5, None, .1), Evidence(5, .9, 10**1000)):
        lex = Lexicon()
        before = lex.dumps()
        with pytest.raises(ValueError):
            promote(lex, b"bad", evidence)
        assert lex.dumps() == before


def test_lattice_revision_cannot_change_encoding_with_same_fingerprint():
    model = Lattice().extend([Candidate(v, "fragment", 3, 1., 2)
                              for v in (b"ab", b"cd")])
    before = model.dumps()
    fingerprint = model.fingerprint
    # In the original code this reassigned the 'ab' terminal to 'cd', also
    # length two: encoding ceased to be lossless, fingerprint was unchanged.
    with pytest.raises(TypeError):
        model.trie[97][98][None] = 257
    for attribute, value in (("trie", {}), ("units", ()), ("parents", ()),
                             ("levels", ()), ("fingerprint", "bad"), ("_sealed", False)):
        with pytest.raises(AttributeError):
            setattr(model, attribute, value)
    with pytest.raises(AttributeError):
        del model.trie
    assert model.decode(model.encode(b"ab")) == b"ab"
    assert model.dumps() == before
    assert model.fingerprint == fingerprint == hashlib.sha256(before.encode()).hexdigest()


def test_exact_published_corpus_and_legitimate_growth_fingerprints_unchanged():
    docs = tuple(corpus())
    model = Lattice.fit(docs)
    assert model.fingerprint == "4f2cc4fcfa1198ce76192d6ccc9c37aee1e98f9ab492e9db9999295b6b430381"
    candidate = next(c for c in discover(docs) if c.raw == b"amber fox")
    stream = model.freeze(candidate.raw)
    grown = model.qualify(candidate, [.98, .97], [.3, .5])
    assert grown.fingerprint == "0bbd791f9d8ad1332ed86896f780b712102d7bd5fccd9a8f89fe435a9ac01510"
    restored = Lattice.loads(grown.dumps())
    assert restored.replay(stream) == candidate.raw
    assert restored.units == grown.units
