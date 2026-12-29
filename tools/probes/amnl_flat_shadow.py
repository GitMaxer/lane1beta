"""Opt-in AMNL observation on the existing Flat tokenizer path.

This is a null-control adapter: Flat still receives the exact native token
sequence from the entire original text. Flat's own encode_text strips boundary
whitespace and prepends a space: this native path is not a byte-lossless codec.
AMNL composite IDs never enter Flat. It cannot establish native compression,
quality, collision or retention gains.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

try:
    from .amnl_lexicon import Lexicon
except ImportError:  # standalone scripts
    from amnl_lexicon import Lexicon


@dataclass(frozen=True)
class ShadowEncoding:
    amnl_ids: tuple[int, ...]
    native_ids: tuple[int, ...]
    source_bytes: int
    lexicon_sha256: str
    native_tokenizer_sha256: str


class FlatShadow:
    """Pin a lexical snapshot and native tokenizer before any presentation."""

    def __init__(self, core, lexicon, *, native_tokenizer_sha256):
        if not isinstance(lexicon, Lexicon):
            raise TypeError("expected AMNL Lexicon")
        if not isinstance(native_tokenizer_sha256, str) or not native_tokenizer_sha256:
            raise ValueError("native tokenizer digest is required")
        if getattr(core, "tokenizer_sha256", None) != native_tokenizer_sha256:
            raise ValueError("native tokenizer digest mismatch")
        if not callable(getattr(core, "encode_text", None)):
            raise TypeError("Flat encode_text is required")
        self._core = core
        self._native_digest = native_tokenizer_sha256
        self._snapshot = lexicon.dumps()
        self._lexicon = Lexicon.loads(self._snapshot)
        self.lexicon_sha256 = hashlib.sha256(self._snapshot.encode("utf-8")).hexdigest()

    def encode(self, raw):
        if not isinstance(raw, bytes):
            raise TypeError("source must be bytes")
        if getattr(self._core, "tokenizer_sha256", None) != self._native_digest:
            raise ValueError("native tokenizer changed since binding")
        if self._lexicon.dumps() != self._snapshot:
            raise ValueError("AMNL snapshot changed since binding")
        # Flat's existing encode_text accepts Unicode. Never replace invalid
        # bytes or normalize: native path must fail rather than lose evidence.
        text = raw.decode("utf-8", errors="strict")
        ids = tuple(self._lexicon.encode(raw))
        if self._lexicon.decode(ids) != raw:
            raise RuntimeError("AMNL byte round trip failed")
        # Encoding each AMNL unit separately would alter GPT-2 BPE boundaries.
        native = tuple(self._core.encode_text(text))
        if any(type(i) is not int or i < 0 for i in native):
            raise ValueError("native encoder returned invalid token IDs")
        return ShadowEncoding(ids, native, len(raw), self.lexicon_sha256, self._native_digest)
