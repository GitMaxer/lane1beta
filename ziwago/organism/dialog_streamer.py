"""Streaming readers for the six dialogue corpora used by the flat organism.

Moved verbatim out of ziwago/organism/flat.py; flat.py re-exports the public
names so existing imports keep working.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import logging
import os
from pathlib import Path
import random
import time
from typing import Dict, List, Tuple

import pyarrow.parquet as pq

from ziwago.app.corpora import PairedDialogueStreamer
from ziwago.app.data import TokenizedDialogPair
from ziwago.app.tokenizer import (
    _GPT2_PAT, _bpe_encode_piece, _init_bpe_worker, _worker_bpe_state,
)


def _bpe_tokenize_raw_pairs_worker(
    raw_batch: List[Tuple[str, str, str, float]]
) -> List[Tuple[str, List[int], List[int], float]]:
    """Выполняется параллельно на 32 ядрах CPU: кодирует пары `(source, stim_str, resp_str, quality)` в BPE ID."""
    vocab, merges, cache = _worker_bpe_state()

    out: List[Tuple[str, List[int], List[int], float]] = []
    for src, sa, sb, q_hint in raw_batch:
        sa_clean = " ".join(sa.replace("User:", "").replace("Assistant:", "").strip().split())
        sb_clean = " ".join(sb.replace("User:", "").replace("Assistant:", "").strip().split())
        if not sa_clean or not sb_clean:
            continue
        if len(sb_clean.split()) > 42:
            continue

        ids_a: List[int] = []
        for p in _GPT2_PAT.findall(" " + sa_clean):
            ids_a.extend(_bpe_encode_piece(p, vocab, merges, cache))

        ids_b: List[int] = []
        for p in _GPT2_PAT.findall(" " + sb_clean):
            ids_b.extend(_bpe_encode_piece(p, vocab, merges, cache))

        if 4 <= len(ids_a) <= 64 and 5 <= len(ids_b) <= 56:
            out.append((src, ids_a, ids_b, float(q_hint)))
    return out


class SixDialogCorporaStreamer:
    """Потоково читает все 6 папок в `data/dialog/` (`ultrachat`, `oasst2`, `personachat`, `personamem`,
    `npc_dialogue`, `daily_dialog` + `cornell`); BPE runs inline for one worker and
    in a process pool when multiple workers are requested."""

    ALL_SOURCES = (
        "ultrachat",
        "oasst2",
        "personachat",
        "personamem",
        "npc_dialogue",
        "daily_dialog_cornell",
    )

    def __init__(self, root: Path, workers: int = 32, seed: int = 42):
        self.root = root
        self.dialog_dir = root / "data" / "dialog"
        self.workers = max(1, min(int(workers), os.cpu_count() or 32))
        self._rng = random.Random(int(seed))

        self.vocab_path = root / "data" / "gpt2" / "vocab.json"
        self.merges_path = root / "data" / "gpt2" / "merges.txt"
        _init_bpe_worker(str(self.vocab_path), str(self.merges_path))

        self._pool = ProcessPoolExecutor(
            max_workers=self.workers,
            initializer=_init_bpe_worker,
            initargs=(str(self.vocab_path), str(self.merges_path)),
        ) if self.workers > 1 else None
        self._closed = False
        self._cornell_helper = PairedDialogueStreamer(root=root)
        self._cursors: Dict[str, int] = {k: 0 for k in self.ALL_SOURCES}
        self._parquet_cursors = {
            name: {"file": 0, "batch": 0, "row": 0, "pair": 0}
            for name in ("ultrachat", "personachat")
        }
        self._line_pair_offsets = {"personamem": 0, "npc_dialogue": 0}
        # Pair offset within the current OASST2 JSONL tree; line cursors alone
        # would discard sibling pairs when a request quota ends mid-tree.
        self._oasst2_pair_offset = 0
        self._parse_rejections: Dict[str, Dict[str, int]] = {}

    def _record_parse_rejection(self, source: str, line_number: int, exc: Exception) -> None:
        reasons = self._parse_rejections.setdefault(source, {})
        error_type = type(exc).__name__
        reasons[error_type] = reasons.get(error_type, 0) + 1
        if reasons[error_type] == 1:
            logging.getLogger(__name__).warning(
                "Skipped malformed %s record at line %d (%s: %s); total is included in stream counts.",
                source, line_number, error_type, exc,
            )

    def export_cursor_state(self) -> Dict[str, object]:
        """Small checkpointable cursor state; readers and process pools stay external."""
        cornell = self._cornell_helper
        rng = getattr(self, "_rng", random.Random(42))
        return {
            "version": 1,
            "sources": dict(self._cursors),
            "parquet": {name: dict(value) for name, value in self._parquet_cursors.items()},
            "line_pair_offsets": dict(self._line_pair_offsets),
            "oasst2_pair_offset": int(self._oasst2_pair_offset),
            "shuffle_rng_state": rng.getstate(),
            "cornell": {
                "conversation": int(getattr(cornell, "_cornell_conv_cursor", 0)),
                "pair_offset": int(getattr(cornell, "_cornell_pair_offset", 0)),
            },
        }

    def load_cursor_state(self, state: Dict[str, object]) -> None:
        """Restore validated source offsets without replacing the live readers."""
        self.validate_cursor_state(state)
        if int(state.get("version", 0)) != 1:
            raise ValueError("Unsupported dialogue cursor state")

        def nonnegative_int(value, label: str) -> int:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid dialogue cursor {label}")
            return int(value)

        sources = state.get("sources", {})
        if not isinstance(sources, dict):
            raise ValueError("Invalid dialogue source cursors")
        for name in self.ALL_SOURCES:
            if name in sources:
                self._cursors[name] = nonnegative_int(sources[name], name)

        parquet = state.get("parquet", {})
        if not isinstance(parquet, dict):
            raise ValueError("Invalid Parquet cursor state")
        for name, fields in self._parquet_cursors.items():
            raw = parquet.get(name)
            if raw is None:
                continue
            if not isinstance(raw, dict):
                raise ValueError(f"Invalid Parquet cursor for {name}")
            for field in fields:
                if field in raw:
                    fields[field] = nonnegative_int(raw[field], f"{name}.{field}")

        line_offsets = state.get("line_pair_offsets", {})
        if not isinstance(line_offsets, dict):
            raise ValueError("Invalid line-pair cursor state")
        for name in self._line_pair_offsets:
            if name in line_offsets:
                self._line_pair_offsets[name] = nonnegative_int(
                    line_offsets[name], f"{name}.pair")
        self._oasst2_pair_offset = nonnegative_int(
            state.get("oasst2_pair_offset", 0), "oasst2.pair")
        cornell = state.get("cornell", {})
        if not isinstance(cornell, dict):
            raise ValueError("Invalid Cornell cursor state")
        helper = self._cornell_helper
        helper._cornell_conv_cursor = nonnegative_int(
            cornell.get("conversation", 0), "cornell.conversation")
        helper._cornell_pair_offset = nonnegative_int(
            cornell.get("pair_offset", 0), "cornell.pair")
        rng_state = state.get("shuffle_rng_state")
        if rng_state is not None:
            self._rng.setstate(rng_state)

    def validate_cursor_state(self, state: Dict[str, object]) -> None:
        """Preflight every cursor field so a bad snapshot cannot partially apply."""
        if not isinstance(state, dict) or int(state.get("version", 0)) != 1:
            raise ValueError("Unsupported dialogue cursor state")

        def nonnegative_int(value, label: str) -> None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid dialogue cursor {label}")

        sources = state.get("sources", {})
        if not isinstance(sources, dict):
            raise ValueError("Invalid dialogue source cursors")
        for name in self.ALL_SOURCES:
            if name in sources:
                nonnegative_int(sources[name], name)
        parquet = state.get("parquet", {})
        if not isinstance(parquet, dict):
            raise ValueError("Invalid Parquet cursor state")
        for name, defaults in self._parquet_cursors.items():
            raw = parquet.get(name)
            if raw is None:
                continue
            if not isinstance(raw, dict):
                raise ValueError(f"Invalid Parquet cursor for {name}")
            for field in defaults:
                if field in raw:
                    nonnegative_int(raw[field], f"{name}.{field}")
        line_offsets = state.get("line_pair_offsets", {})
        if not isinstance(line_offsets, dict):
            raise ValueError("Invalid line-pair cursor state")
        for name in self._line_pair_offsets:
            if name in line_offsets:
                nonnegative_int(line_offsets[name], f"{name}.pair")
        nonnegative_int(state.get("oasst2_pair_offset", 0), "oasst2.pair")
        cornell = state.get("cornell", {})
        if not isinstance(cornell, dict):
            raise ValueError("Invalid Cornell cursor state")
        nonnegative_int(cornell.get("conversation", 0), "cornell.conversation")
        nonnegative_int(cornell.get("pair_offset", 0), "cornell.pair")
        rng_state = state.get("shuffle_rng_state")
        if rng_state is not None:
            try:
                random.Random().setstate(rng_state)
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid dialogue shuffle RNG state") from exc

    def close(self) -> None:
        """Stop tokenizer workers; safe to call repeatedly."""
        self._closed = True
        pool = getattr(self, "_pool", None)
        if pool is None:
            return
        self._pool = None
        pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        if getattr(self, "_closed", False):
            raise RuntimeError("Corpus streamer is closed")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def _sample_parquet_pairs(self, source: str, files: List[Path], column: str,
                              pair_rows, n_pairs: int) -> List[Tuple[str, str, str, float]]:
        """Resume Parquet ingestion at the exact next file/batch/row/pair."""
        if n_pairs <= 0 or not files:
            return []
        cursor = self._parquet_cursors.setdefault(
            source, {"file": 0, "batch": 0, "row": 0, "pair": 0})
        file_index = int(cursor.get("file", 0))
        if not 0 <= file_index < len(files):
            file_index = 0
            cursor.update(file=0, batch=0, row=0, pair=0)
        out: List[Tuple[str, str, str, float]] = []
        for current_file in range(file_index, len(files)):
            batch_start = int(cursor.get("batch", 0)) if current_file == file_index else 0
            row_start = int(cursor.get("row", 0)) if current_file == file_index else 0
            pair_start = int(cursor.get("pair", 0)) if current_file == file_index else 0
            try:
                parquet = pq.ParquetFile(files[current_file], memory_map=True)
                batches = parquet.iter_batches(
                    batch_size=128 if source == "ultrachat" else 64,
                    columns=[column])
                for batch_index, batch in enumerate(batches):
                    if batch_index < batch_start:
                        continue
                    rows = batch.column(column).to_pylist()
                    first_row = row_start if batch_index == batch_start else 0
                    for row_index in range(first_row, len(rows)):
                        candidates = list(pair_rows(rows[row_index]))
                        skip_pairs = (pair_start if current_file == file_index
                                      and batch_index == batch_start
                                      and row_index == first_row else 0)
                        for pair_index, candidate in enumerate(candidates):
                            if pair_index < skip_pairs:
                                continue
                            if candidate is not None:
                                out.append((source, candidate[0], candidate[1], candidate[2]))
                            if len(out) >= n_pairs:
                                if pair_index + 1 < len(candidates):
                                    cursor.update(file=current_file, batch=batch_index,
                                                  row=row_index, pair=pair_index + 1)
                                else:
                                    cursor.update(file=current_file, batch=batch_index,
                                                  row=row_index + 1, pair=0)
                                return out
                        cursor.update(file=current_file, batch=batch_index,
                                      row=row_index + 1, pair=0)
                    cursor.update(file=current_file, batch=batch_index + 1, row=0, pair=0)
            except Exception as exc:
                self._record_parse_rejection(source, 0, exc)
            cursor.update(file=current_file + 1, batch=0, row=0, pair=0)
        cursor.update(file=0, batch=0, row=0, pair=0)
        return out

    def _sample_ultrachat(self, n_pairs: int) -> List[Tuple[str, str, str, float]]:
        uc_dir = self.dialog_dir / "ultrachat" / "data"
        files = sorted(uc_dir.glob("*.parquet")) if uc_dir.exists() else []
        def pairs(messages):
            if not messages or len(messages) < 2:
                return
            for first, second in zip(messages, messages[1:]):
                if first.get("role") == "user" and second.get("role") == "assistant":
                    prompt = str(first.get("content", "")).strip()
                    response = str(second.get("content", "")).strip()
                    if 15 <= len(prompt) <= 320 and len(response) >= 20:
                        yield prompt, response, 1.25

        return self._sample_parquet_pairs("ultrachat", files, "messages", pairs, n_pairs)

    def _sample_oasst2(self, n_pairs: int) -> List[Tuple[str, str, str, float]]:
        oasst_file = self.dialog_dir / "oasst2" / "2023-11-05_oasst2_ready.trees.jsonl.gz"
        if not oasst_file.exists() or n_pairs <= 0:
            return []
        out: List[Tuple[str, str, str, float]] = []
        start_line = self._cursors["oasst2"]
        start_pair_offset = int(getattr(self, "_oasst2_pair_offset", 0))

        def _iter_tree_pairs(node: dict):
            if node.get("lang") == "en" and node.get("role") == "prompter":
                p_txt = str(node.get("text", "")).strip()
                for rep in node.get("replies", []) or []:
                    if rep.get("lang") == "en" and rep.get("role") == "assistant":
                        r_txt = str(rep.get("text", "")).strip()
                        if len(p_txt) >= 12 and len(r_txt) >= 15:
                            yield ("oasst2", p_txt, r_txt, 1.35)
                        for child in rep.get("replies", []) or []:
                            yield from _iter_tree_pairs(child)
            else:
                for rep in node.get("replies", []) or []:
                    yield from _iter_tree_pairs(rep)

        with gzip.open(oasst_file, "rt", encoding="utf-8", errors="ignore") as f:
            for l_i, ln in enumerate(f):
                if l_i < start_line:
                    continue
                try:
                    tree = json.loads(ln)
                except Exception as exc:
                    self._record_parse_rejection("oasst2", l_i + 1, exc)
                    self._cursors["oasst2"] = l_i + 1
                    self._oasst2_pair_offset = 0
                    continue
                pair_offset = start_pair_offset if l_i == start_line else 0
                seen_pairs = 0
                try:
                    prompt = tree.get("prompt")
                    if isinstance(prompt, dict):
                        for pair in _iter_tree_pairs(prompt):
                            if seen_pairs < pair_offset:
                                seen_pairs += 1
                                continue
                            out.append(pair)
                            seen_pairs += 1
                            if len(out) >= n_pairs:
                                self._cursors["oasst2"] = l_i
                                self._oasst2_pair_offset = seen_pairs
                                return out
                except Exception as exc:
                    self._record_parse_rejection("oasst2", l_i + 1, exc)
                    self._cursors["oasst2"] = l_i + 1
                    self._oasst2_pair_offset = 0
                    continue
                self._cursors["oasst2"] = l_i + 1
                self._oasst2_pair_offset = 0
            else:
                self._cursors["oasst2"] = 0
                self._oasst2_pair_offset = 0
        return out

    def _sample_personachat(self, n_pairs: int) -> List[Tuple[str, str, str, float]]:
        pc_file = self.dialog_dir / "personachat" / "data" / "train-00000-of-00001.parquet"
        files = [pc_file] if pc_file.exists() else []

        def pairs(utterances):
            for item in utterances or ():
                history = item.get("history", [])
                candidates = item.get("candidates", [])
                if history and candidates:
                    prompt = str(history[-1]).strip()
                    response = str(candidates[-1]).strip()
                    if len(prompt) >= 10 and len(response) >= 10:
                        yield prompt, response, 1.15

        return self._sample_parquet_pairs("personachat", files, "utterances", pairs, n_pairs)

    def _sample_personamem(self, n_pairs: int) -> List[Tuple[str, str, str, float]]:
        if n_pairs <= 0:
            return []
        pm_file = self.dialog_dir / "personamem" / "shared_contexts_32k.jsonl"
        if not pm_file.exists():
            pm_file = self.dialog_dir / "personamem" / "shared_contexts_128k.jsonl"
        if not pm_file.exists():
            return []
        out: List[Tuple[str, str, str, float]] = []
        start_l = self._cursors["personamem"]
        pair_offset = int(self._line_pair_offsets.get("personamem", 0))
        with pm_file.open("r", encoding="utf-8", errors="ignore") as f:
            for l_i, ln in enumerate(f):
                if l_i < start_l:
                    continue
                try:
                    d = json.loads(ln)
                    msgs = next(iter(d.values()))
                    pairs = []
                    for m_a, m_b in zip(msgs, msgs[1:]):
                        if m_a.get("role") == "user" and m_b.get("role") == "assistant":
                            ca = str(m_a.get("content", "")).strip()
                            cb = str(m_b.get("content", "")).strip()
                            if len(ca) >= 15 and len(cb) >= 15:
                                pairs.append(("personamem", ca, cb, 1.20))
                except Exception as exc:
                    self._record_parse_rejection("personamem", l_i + 1, exc)
                    self._cursors["personamem"] = l_i + 1
                    self._line_pair_offsets["personamem"] = 0
                    continue
                start = pair_offset if l_i == start_l else 0
                for pair_index in range(start, len(pairs)):
                    out.append(pairs[pair_index])
                    if len(out) >= n_pairs:
                        if pair_index + 1 < len(pairs):
                            self._cursors["personamem"] = l_i
                            self._line_pair_offsets["personamem"] = pair_index + 1
                        else:
                            self._cursors["personamem"] = l_i + 1
                            self._line_pair_offsets["personamem"] = 0
                        return out
                self._cursors["personamem"] = l_i + 1
                self._line_pair_offsets["personamem"] = 0
            else:
                self._cursors["personamem"] = 0
                self._line_pair_offsets["personamem"] = 0
        return out

    def _sample_npc_dialogue(self, n_pairs: int) -> List[Tuple[str, str, str, float]]:
        if n_pairs <= 0:
            return []
        npc_file = self.dialog_dir / "npc_dialogue" / "rpg-quests-dialogue.jsonl"
        if not npc_file.exists():
            return []
        out: List[Tuple[str, str, str, float]] = []
        start_l = self._cursors["npc_dialogue"]
        pair_offset = int(self._line_pair_offsets.get("npc_dialogue", 0))
        with npc_file.open("r", encoding="utf-8", errors="ignore") as f:
            for l_i, ln in enumerate(f):
                if l_i < start_l:
                    continue
                try:
                    obj = json.loads(ln)
                    msgs = obj.get("messages", [])
                    pairs = []
                    for m_a, m_b in zip(msgs, msgs[1:]):
                        if m_a.get("role") == "user" and m_b.get("role") == "assistant":
                            ca = str(m_a.get("content", "")).strip()
                            cb = str(m_b.get("content", "")).strip()
                            if len(ca) >= 6 and len(cb) >= 12:
                                pairs.append(("npc_dialogue", ca, cb, 1.10))
                except Exception as exc:
                    self._record_parse_rejection("npc_dialogue", l_i + 1, exc)
                    self._cursors["npc_dialogue"] = l_i + 1
                    self._line_pair_offsets["npc_dialogue"] = 0
                    continue
                start = pair_offset if l_i == start_l else 0
                for pair_index in range(start, len(pairs)):
                    out.append(pairs[pair_index])
                    if len(out) >= n_pairs:
                        if pair_index + 1 < len(pairs):
                            self._cursors["npc_dialogue"] = l_i
                            self._line_pair_offsets["npc_dialogue"] = pair_index + 1
                        else:
                            self._cursors["npc_dialogue"] = l_i + 1
                            self._line_pair_offsets["npc_dialogue"] = 0
                        return out
                self._cursors["npc_dialogue"] = l_i + 1
                self._line_pair_offsets["npc_dialogue"] = 0
            else:
                self._cursors["npc_dialogue"] = 0
                self._line_pair_offsets["npc_dialogue"] = 0
        return out

    def _sample_daily_dialog_cornell(self, n_pairs: int) -> List[Tuple[str, str, str, float]]:
        pairs = self._cornell_helper.stream_paired_dialogues(n_pairs=n_pairs)
        return [("daily_dialog_cornell", p.stimulus_text, p.response_text, 1.15) for p in pairs]

    def stream_mixed_dialogue_wave(
        self,
        total_pairs: int = 3000,
    ) -> Tuple[List[TokenizedDialogPair], Dict[str, int], float]:
        """Collect a balanced dialogue wave and tokenize inline or with the worker pool."""
        if getattr(self, "_closed", False):
            raise RuntimeError("Corpus streamer is closed")
        t0 = time.perf_counter()
        per_src = max(1, total_pairs // 6)

        raw_all: List[Tuple[str, str, str, float]] = []
        raw_all.extend(self._sample_ultrachat(per_src))
        raw_all.extend(self._sample_oasst2(per_src))
        raw_all.extend(self._sample_personachat(per_src))
        raw_all.extend(self._sample_personamem(per_src))
        raw_all.extend(self._sample_npc_dialogue(per_src))
        raw_all.extend(self._sample_daily_dialog_cornell(total_pairs - len(raw_all)))

        self._rng.shuffle(raw_all)
        chunk_sz = max(1, (len(raw_all) + self.workers - 1) // self.workers)
        batches = [raw_all[i : i + chunk_sz] for i in range(0, len(raw_all), chunk_sz)]
        if self._pool is None:
            tok_lists = list(map(_bpe_tokenize_raw_pairs_worker, batches))
        else:
            tok_lists = list(self._pool.map(_bpe_tokenize_raw_pairs_worker, batches))

        pairs_out: List[TokenizedDialogPair] = []
        counts: Dict[str, int] = {k: 0 for k in self.ALL_SOURCES}
        for sub in tok_lists:
            for src, ids_a, ids_b, q_h in sub:
                pairs_out.append(TokenizedDialogPair(src, ids_a, ids_b, q_h))
                counts[src] = counts.get(src, 0) + 1

        for source, reasons in self._parse_rejections.items():
            for error_type, count in reasons.items():
                counts[f"rejected_{source}_{error_type}"] = count
        for error_type, count in self._cornell_helper.rejection_counts().items():
            counts[f"rejected_cornell_{error_type}"] = count
        return pairs_out, counts, round(time.perf_counter() - t0, 3)
