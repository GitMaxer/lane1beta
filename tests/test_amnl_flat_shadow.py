"""Fast contract tests; no Flat dynamics or training claim."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "probes"))
from amnl_lexicon import Lexicon
from amnl_flat_shadow import FlatShadow


def must_fail(error, action):
    try:
        action()
    except error:
        return
    raise AssertionError(f"expected {error}")


def test_full_text_native_tokenization_not_unit_by_unit():
    calls = []
    def native(text):
        calls.append(text)
        return [7] if text == "abc" else [8, 9]
    core = SimpleNamespace(encode_text=native, tokenizer_sha256="native")
    lex = Lexicon()
    lex.add(list(b"ab"))
    result = FlatShadow(core, lex, native_tokenizer_sha256="native").encode(b"abc")
    assert result.amnl_ids == (256, ord("c"))
    assert result.native_ids == (7,) and calls == ["abc"]
    assert result.source_bytes == 3


def test_pinned_lexicon_and_changed_native_tokenizer():
    core = SimpleNamespace(encode_text=lambda s: [len(s)], tokenizer_sha256="a")
    lex = Lexicon()
    bridge = FlatShadow(core, lex, native_tokenizer_sha256="a")
    before = bridge.encode(b"xy")
    lex.add(list(b"xy"))
    assert bridge.encode(b"xy") == before
    assert FlatShadow(core, lex, native_tokenizer_sha256="a").encode(b"xy").amnl_ids == (256,)
    core.tokenizer_sha256 = "b"
    must_fail(ValueError, lambda: bridge.encode(b"xy"))


def test_reject_lossy_or_incompatible_inputs():
    core = SimpleNamespace(encode_text=lambda s: [0], tokenizer_sha256="a")
    lex = Lexicon()
    must_fail(ValueError, lambda: FlatShadow(core, lex, native_tokenizer_sha256="b"))
    bridge = FlatShadow(core, lex, native_tokenizer_sha256="a")
    must_fail(UnicodeDecodeError, lambda: bridge.encode(b"\xff"))
    must_fail(TypeError, lambda: bridge.encode("abc"))
    core.encode_text = lambda s: [True]
    must_fail(ValueError, lambda: bridge.encode(b"abc"))


if __name__ == "__main__":
    tests = [fn for name, fn in globals().copy().items() if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
