from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

from .config import HARD, NONE
from .state import EOS_TOKEN, Token

CACHE = Path("D:/Ziwago18-storage/v1_spec/annotated_ud2000.json")
CACHE_SHA256 = "a8232689754b4e3222073cbc92f57fe9c5a0c617a4510730789c256ddf3fe6ba"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_cached_corpus(path=CACHE, train_count=None, dev_count=None, test_count=None):
    path = Path(path)
    actual = digest(path)
    if actual != CACHE_SHA256:
        raise ValueError("Corpus cache SHA-256 differs from the pinned UD EWT annotation; no automatic reparse")
    cached = json.loads(path.read_text(encoding="utf-8"))
    documents, selections = {}, {}
    for split, count in zip(("train", "dev", "test"), (train_count, dev_count, test_count)):
        rows = cached["documents"][split]
        count = len(rows) if count is None else count
        if not isinstance(count, int) or not 0 < count <= len(rows):
            raise ValueError(f"{split} count must be between 1 and {len(rows)}")
        documents[split] = []
        for row in rows[:count]:
            if not row or row[-1]["text"] != "EOS" or any(t["text"] == "EOS" for t in row[:-1]):
                raise ValueError("Each cached document must contain exactly one terminal EOS")
            documents[split].append([Token(**token) for token in row[:-1]])
        selections[split] = cached["parsed"][split][:count]
    return documents, {"cache_path": str(path), "cache_sha256": actual,
                       "cache_status": "verified_read_only", "metadata": cached["metadata"],
                       "selected": selections, "counts": {s: len(d) for s, d in documents.items()},
                       "N_mem": sum(len(d) + 1 for d in documents["train"])}


def gold_fields(document, vocabulary):
    return [(t.text, t.role, vocabulary.concept(t), "BOUNDARY" if t.text in HARD else "NONE")
            for t in document] + [("EOS", "EOS", NONE, "EOS")]


def prompt_tokens(text, vocabulary):
    if not isinstance(text, str):
        return list(text)
    by_lower = {}
    for word, token in vocabulary.tokens.items():
        by_lower.setdefault(word.lower(), token)
    tokens = []
    for word in re.findall(r"\w+(?:['’-]\w+)*|[^\w\s]", text, flags=re.UNICODE):
        known = vocabulary.tokens.get(word, by_lower.get(word.lower()))
        if known is not None:
            tokens.append(Token(word, known.lemma, known.upos, xpos=known.xpos))
        else:
            tokens.append(Token(word, word.lower(), "PUNCT" if re.fullmatch(r"[^\w\s]", word) else "X"))
    return tokens


def tokens_to_dict(documents):
    return [[asdict(token) for token in document] for document in documents]
