"""corpora — потоковые загрузчики диалоговых корпусов (Cornell Movie-Dialogs и др.).

Вынесено из train_ziwago_v13_son_reflective_organism.py (#31, 2026-11-12):
StimulusResponsePair + PairedDialogueStreamer (verbatim, marker-based surgery).
Зависит только от GPT2-BPE токенизатора v9 (фундаментальный, остаётся) + pyarrow + stdlib;
НЕ тянет v13-движок (ZiwagoReflectiveOrganismV13) и v11.5. v14 импортирует отсюда;
v13 ре-экспортирует для обратной совместимости.
"""
from __future__ import annotations

import ast
import gzip
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pyarrow.parquet as pq

from ziwago.app.tokenizer import (
    _GPT2_PAT, _bpe_encode_piece, _init_bpe_worker, _worker_bpe_state,
)
import ziwago.app.tokenizer as _gpt2_mod


@dataclass
class StimulusResponsePair:
    pair_uid: str
    domain: str
    stimulus_text: str
    response_text: str
    stimulus_ids: List[int]
    response_ids: List[int]

    def __post_init__(self) -> None:
        if not isinstance(self.pair_uid, str) or not self.pair_uid.strip():
            raise ValueError("pair_uid must be a nonempty string.")
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("domain must be a nonempty string.")
        if not isinstance(self.stimulus_text, str) or not self.stimulus_text.strip():
            raise ValueError("stimulus_text must be a nonempty string.")
        if not isinstance(self.response_text, str) or not self.response_text.strip():
            raise ValueError("response_text must be a nonempty string.")
        for field_name in ("stimulus_ids", "response_ids"):
            ids = getattr(self, field_name)
            if not isinstance(ids, list) or not ids:
                raise ValueError(f"{field_name} must be a nonempty list of token IDs.")
            if any(not isinstance(token_id, int) or isinstance(token_id, bool)
                   or token_id < 0 for token_id in ids):
                raise ValueError(f"{field_name} must contain nonnegative integer token IDs.")


class PairedDialogueStreamer:
    """Извлекает чистые диалоговые пары `(Stimulus A -> Response B)` без театральных меток `CHARACTER :`
    из `Cornell Movie-Dialogs` (`129,955` пар), `BookCorpus`, `TinyStories`, `WikiText-103` и любых
    пользовательских диалоговых датасетов (`--extra-dialog-path`)."""

    def __init__(self, root: Path, extra_dialog_path: Optional[Path] = None):
        self.root = root
        self.data_dir = root / "data"
        self.extra_dialog_path = extra_dialog_path

        vocab_path = self.data_dir / "gpt2" / "vocab.json"
        merges_path = self.data_dir / "gpt2" / "merges.txt"
        _init_bpe_worker(str(vocab_path), str(merges_path))

        self._cornell_lines_map: Dict[str, str] = {}
        self._cornell_conv_cursor: int = 0
        self._cornell_pair_offset: int = 0
        self._parse_rejections: Dict[str, int] = {}
        self._load_cornell_lines_index()

    def rejection_counts(self) -> Dict[str, int]:
        return dict(self._parse_rejections)

    def _record_rejection(self, reason: str, message: str, *args) -> None:
        count = self._parse_rejections.get(reason, 0) + 1
        self._parse_rejections[reason] = count
        if count == 1 or count % 100 == 0:
            logging.getLogger(__name__).warning(message, *args)

    def reset(self) -> None:
        """Restart the Cornell stream; cumulative parse-rejection counts remain."""
        self._cornell_conv_cursor = 0
        self._cornell_pair_offset = 0

    def _encode(self, text: str) -> List[int]:
        text = str(text).strip()
        if not text:
            return []
        vocab, merges, cache = _worker_bpe_state()
        ids: List[int] = []
        for p in _GPT2_PAT.findall(" " + text):
            ids.extend(
                _bpe_encode_piece(
                    p,
                    vocab,
                    merges,
                    cache,
                )
            )
        return ids

    def _load_cornell_lines_index(self) -> None:
        pq_path = self.data_dir / "cornell" / "data" / "movie_lines-00000-of-00001.parquet"
        if not pq_path.exists():
            conv_path = self.data_dir / "cornell" / "movie_conversations.txt"
            if conv_path.exists():
                self._record_rejection(
                    "MissingCornellLinesParquet",
                    "Cornell conversations exist at %s, but line index parquet is missing at %s; "
                    "all Cornell pairs will be skipped.",
                    conv_path, pq_path,
                )
            return
        pf = pq.ParquetFile(pq_path, memory_map=True)
        for b in pf.iter_batches(batch_size=50_000, columns=["lineID", "utterance"]):
            d = b.to_pydict()
            for lid, utt in zip(d["lineID"], d["utterance"]):
                if lid and utt:
                    # Очищаем реплику без имени персонажа, чтобы в ответах были только чистые мысли!
                    clean_u = " ".join(str(utt).strip().split())
                    if len(clean_u) >= 12:
                        self._cornell_lines_map[str(lid).strip()] = clean_u
        if not self._cornell_lines_map:
            self._record_rejection(
                "EmptyCornellLinesIndex",
                "Cornell line index at %s contains no usable utterances; Cornell pairs will be skipped.",
                pq_path,
            )

    def _iter_extra_records(self, path: Path):
        """Yield valid object records from JSON, JSONL, or compressed JSONL."""
        name = path.name.lower()
        if name.endswith(".jsonl.gz"):
            try:
                with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
                    yield from self._iter_jsonl_records(handle, path)
            except (OSError, EOFError) as exc:
                self._record_rejection(
                    "CompressedJSONLReadError", "Could not read compressed dialogue file %s (%s).",
                    path, exc)
            return
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                yield from self._iter_jsonl_records(handle, path)
            return
        if path.suffix.lower() == ".json":
            try:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    records = json.load(handle)
            except json.JSONDecodeError as exc:
                self._record_rejection(
                    type(exc).__name__, "Skipped malformed JSON file %s (%s).", path, exc)
                return
            if isinstance(records, dict):
                records = [records]
            if not isinstance(records, list):
                self._record_rejection(
                    "UnexpectedJSONType", "Skipped JSON file %s: root must be an object or array.", path)
                return
            for index, record in enumerate(records):
                if isinstance(record, dict):
                    yield index, record
                else:
                    self._record_rejection(
                        "UnexpectedJSONType", "Skipped non-object record %d in %s.", index + 1, path)
            return
        self._record_rejection(
            "UnsupportedExtraFormat",
            "Unsupported extra dialogue format %s; expected .json, .jsonl, or .jsonl.gz.",
            path,
        )

    def _iter_jsonl_records(self, handle, path: Path):
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                self._record_rejection(
                    type(exc).__name__, "Skipped malformed JSONL record %s:%d (%s).",
                    path, index + 1, exc)
                continue
            if not isinstance(record, dict):
                self._record_rejection(
                    "UnexpectedJSONType", "Skipped non-object JSONL record %s:%d.",
                    path, index + 1)
                continue
            yield index, record

    def stream_paired_dialogues(self, n_pairs: int = 2500) -> List[StimulusResponsePair]:
        """Collect up to `n_pairs`; extra JSON records are capped at half the request.

        Cornell calls resume at the next unreturned adjacent-reply pair. Call
        :meth:`reset` to start that source over; parse counters stay cumulative.
        """
        if isinstance(n_pairs, bool) or not isinstance(n_pairs, int) or n_pairs < 0:
            raise ValueError("n_pairs must be a nonnegative integer.")
        if n_pairs == 0:
            return []
        pairs: List[StimulusResponsePair] = []

        # Extra records receive an explicit half-request budget; Cornell can fill the remainder.
        extra_pair_budget = n_pairs // 2
        if self.extra_dialog_path is not None:
            ext_p = self.extra_dialog_path
            if not ext_p.exists():
                self._record_rejection(
                    "MissingExtraDialogFile", "Extra dialogue file does not exist: %s", ext_p)
            elif extra_pair_budget:
                source_id = ext_p.name
                for suffix in (".jsonl.gz", ".jsonl", ".json"):
                    if source_id.lower().endswith(suffix):
                        source_id = source_id[:-len(suffix)]
                        break
                for idx, obj in self._iter_extra_records(ext_p):
                    if len(pairs) >= extra_pair_budget:
                        break
                    sa = str(obj.get("prompt") or obj.get("stimulus") or obj.get("question") or obj.get("input") or "").strip()
                    sb = str(obj.get("response") or obj.get("answer") or obj.get("output") or obj.get("target") or "").strip()
                    if sa and sb:
                        ids_a, ids_b = self._encode(sa), self._encode(sb)
                        if len(ids_a) >= 4 and len(ids_b) >= 4:
                            pairs.append(StimulusResponsePair(
                                f"extra_{source_id}_{idx:06d}", f"extra_dialog:{source_id}",
                                sa, sb, ids_a, ids_b))

        # Cornell produces adjacent turn pairs A→B, B→C, ... within each conversation.
        conv_file = self.data_dir / "cornell" / "movie_conversations.txt"
        if conv_file.exists():
            with conv_file.open("r", encoding="latin-1", errors="ignore") as f:
                for line_idx, ln in enumerate(f):
                    if line_idx < self._cornell_conv_cursor:
                        continue
                    parts = ln.strip().split(" +++$+++ ")
                    if len(parts) < 4:
                        if ln.strip():
                            self._record_rejection(
                                "MalformedConversationLine",
                                "Skipped malformed Cornell conversation line %d.", line_idx + 1)
                        self._cornell_conv_cursor = line_idx + 1
                        self._cornell_pair_offset = 0
                        continue
                    try:
                        lids = ast.literal_eval(parts[3])
                        if (not isinstance(lids, (list, tuple))
                                or any(not isinstance(lid, (str, int)) for lid in lids)):
                            raise ValueError("conversation IDs must be a list of strings or integers")
                    except (SyntaxError, ValueError, TypeError) as exc:
                        self._record_rejection(
                            type(exc).__name__,
                            "Skipped malformed Cornell conversation at line %d (%s: %s).",
                            line_idx + 1, type(exc).__name__, exc)
                        self._cornell_conv_cursor = line_idx + 1
                        self._cornell_pair_offset = 0
                        continue
                    pair_count = max(0, len(lids) - 1)
                    resume_offset = (self._cornell_pair_offset
                                     if line_idx == self._cornell_conv_cursor else 0)
                    for pair_index, (a_id, b_id) in enumerate(zip(lids, lids[1:])):
                        if pair_index < resume_offset:
                            continue
                        ua = self._cornell_lines_map.get(str(a_id))
                        ub = self._cornell_lines_map.get(str(b_id))
                        if not ua or not ub:
                            continue
                        wa, wb = ua.split(), ub.split()
                        if 5 <= len(wa) <= 36 and 6 <= len(wb) <= 38:
                            ids_a = self._encode(ua)
                            ids_b = self._encode(ub)
                            if len(ids_a) >= 5 and len(ids_b) >= 6:
                                pairs.append(
                                    StimulusResponsePair(
                                        pair_uid=f"cornell_pair_{a_id}_{b_id}",
                                        domain="cornell_dialogs",
                                        stimulus_text=ua,
                                        response_text=ub,
                                        stimulus_ids=ids_a,
                                        response_ids=ids_b,
                                    )
                                )
                                if len(pairs) >= n_pairs:
                                    next_pair = pair_index + 1
                                    if next_pair < pair_count:
                                        self._cornell_conv_cursor = line_idx
                                        self._cornell_pair_offset = next_pair
                                    else:
                                        self._cornell_conv_cursor = line_idx + 1
                                        self._cornell_pair_offset = 0
                                    return pairs
                    self._cornell_conv_cursor = line_idx + 1
                    self._cornell_pair_offset = 0
        return pairs

