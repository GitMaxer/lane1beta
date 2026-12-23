"""Streaming JSONL training pairs. The cursor is always a physical byte boundary."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import unicodedata


@dataclass(frozen=True)
class Record:
    prompt: str
    answer: str
    key: str
    cursor: int
    instruction: str = ""


def _text(x):
    if not isinstance(x, str) or not x.strip():
        raise ValueError("Expected nonempty text")
    return x.strip()


def _decode(row):
    if not isinstance(row, dict):
        raise ValueError("Expected JSON object")
    if "instruction" in row:
        prompt, answer = _text(row["instruction"]), _text(row["response"])
        context = row.get("context", "")
        if not isinstance(context, str):
            raise ValueError("Invalid Dolly context")
        group = row.get("group", prompt)
        if context.strip():
            prompt += "\n" + context.strip()
    else:
        prompt, answer = _text(row["prompt"]), _text(row["answer"])
        group = row.get("group", prompt)
    normalized = " ".join(unicodedata.normalize("NFKC", _text(group)).casefold().split())
    return prompt, answer, hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def records(path, *, split, rank=0, world=1, start=0):
    """Split first, then shard groups. Explicit group must span all related prompts."""
    if (split not in ("train", "heldout") or any(type(x) is not int for x in (rank, world, start))
            or not 0 <= rank < world or start < 0):
        raise ValueError("Invalid split, shard or cursor")
    with Path(path).open("rb") as f:
        end = f.seek(0, 2)
        if start > end:
            raise ValueError("Cursor past EOF")
        if 0 < start < end:
            f.seek(start-1)
            if f.read(1) != b"\n":
                raise ValueError("Cursor inside JSONL record")
        f.seek(start)
        while raw := f.readline():
            try:
                row = json.loads(raw)
                prompt, answer, key = _decode(row)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"Invalid record at byte {start}") from exc
            start = f.tell()
            if (int(key[:16], 16) % 10 == 0) != (split == "heldout"):
                continue
            if int(key[16:32], 16) % world == rank:
                yield Record(prompt, answer, key, start, row.get("instruction", prompt).strip())
