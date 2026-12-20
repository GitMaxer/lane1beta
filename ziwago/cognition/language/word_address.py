"""Whole-word addresses for the SDR half of a CA3 cue.

These integers are never BPE IDs and must never enter a token vocabulary.
Retain case as the native BPE stream does, regardless of word position.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata


def word_addresses(text: str) -> list[int]:
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text))
    return [(1 << 64) + int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:8], "big")
            for word in words]
