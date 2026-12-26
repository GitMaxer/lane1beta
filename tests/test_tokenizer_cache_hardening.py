from concurrent.futures import ThreadPoolExecutor

import ziwago.app.tokenizer as tokenizer


def test_cache_admission_all_paths(monkeypatch):
    monkeypatch.setattr(tokenizer, "_BPE_CACHE_MAX_ENTRIES", 1)
    vocab = {"a": 1, "b": 2, "ab": 3}
    cache = {}
    encode = tokenizer._bpe_encode_piece
    assert encode("a", vocab, {}, cache) == [1]
    assert encode("ab", vocab, {}, cache) == [3]
    assert encode("ba", vocab, {}, cache) == [2, 1]
    assert list(cache) == ["a"]


def test_cache_results_are_independent():
    cache = {}
    encode = tokenizer._bpe_encode_piece
    vocab = {"a": 1, "b": 2}
    for piece, expected in [("a", [1]), ("ab", [1, 2])]:
        first = encode(piece, vocab, {}, cache)
        first.clear()
        second = encode(piece, vocab, {}, cache)
        assert second == expected
        second.append(99)
        assert encode(piece, vocab, {}, cache) == expected


def test_long_piece_not_cached(monkeypatch):
    monkeypatch.setattr(tokenizer, "_BPE_CACHE_MAX_PIECE_CHARS", 2)
    cache = {}
    assert tokenizer._bpe_encode_piece("aaa", {"a": 1}, {}, cache) == [1, 1, 1]
    assert not cache


def test_concurrent_admission(monkeypatch):
    monkeypatch.setattr(tokenizer, "_BPE_CACHE_MAX_ENTRIES", 3)
    vocab = {str(i): i for i in range(100)}
    cache = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(
            lambda i: tokenizer._bpe_encode_piece(str(i), vocab, {}, cache),
            range(100),
        ))
    assert results == [[i] for i in range(100)]
    assert len(cache) == 3
