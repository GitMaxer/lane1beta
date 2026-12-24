from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest

import ziwago.organism.flat as flat
import ziwago.organism.dialog_streamer as dialog_streamer


def _streamer(root: Path):
    streamer = object.__new__(flat.SixDialogCorporaStreamer)
    streamer.root = root
    streamer.dialog_dir = root / "data" / "dialog"
    streamer._cursors = {name: 0 for name in streamer.ALL_SOURCES}
    streamer._parquet_cursors = {
        name: {"file": 0, "batch": 0, "row": 0, "pair": 0}
        for name in ("ultrachat", "personachat")}
    streamer._line_pair_offsets = {"personamem": 0, "npc_dialogue": 0}
    streamer._parse_rejections = {}
    streamer._rng = random.Random(42)
    streamer._oasst2_pair_offset = 0
    streamer._cornell_helper = SimpleNamespace(_cornell_conv_cursor=0,
                                               _cornell_pair_offset=0)
    return streamer


def _dialogue_messages(prefix: str):
    return [
        {"role": "user", "content": f"{prefix} first user prompt long enough"},
        {"role": "assistant", "content": f"{prefix} first assistant answer long enough"},
        {"role": "user", "content": f"{prefix} second user prompt long enough"},
        {"role": "assistant", "content": f"{prefix} second assistant answer long enough"},
    ]


class _FakeBatch:
    def __init__(self, column_name, rows):
        self.column_name = column_name
        self.rows = rows

    def column(self, name):
        assert name == self.column_name
        return SimpleNamespace(to_pylist=lambda: self.rows)


class _FakeParquetFile:
    rows_by_path = {}

    def __init__(self, path, **_kwargs):
        self.path = str(path)

    def iter_batches(self, *, batch_size, columns):
        assert batch_size > 0
        column_name = columns[0]
        yield _FakeBatch(column_name, self.rows_by_path[self.path])


def test_parquet_cursor_resumes_at_sibling_pair_in_same_row(tmp_path, monkeypatch):
    streamer = _streamer(tmp_path)
    ultra = streamer.dialog_dir / "ultrachat" / "data"
    personachat = streamer.dialog_dir / "personachat" / "data"
    ultra.mkdir(parents=True)
    personachat.mkdir(parents=True)
    ultra_file = ultra / "part-000.parquet"
    persona_file = personachat / "train-00000-of-00001.parquet"
    ultra_file.touch()
    persona_file.touch()
    messages = _dialogue_messages("ultra")
    utterances = [
        {"history": [f"persona {i} prompt is sufficiently long"],
         "candidates": [f"persona {i} answer is sufficiently long"]}
        for i in (1, 2)
    ]
    _FakeParquetFile.rows_by_path = {
        str(ultra_file): [messages],
        str(persona_file): [utterances],
    }
    monkeypatch.setattr(dialog_streamer.pq, "ParquetFile", _FakeParquetFile)

    first = streamer._sample_ultrachat(1)
    second = streamer._sample_ultrachat(1)
    assert first[0][2].startswith("ultra first assistant")
    assert second[0][2].startswith("ultra second assistant")

    first_persona = streamer._sample_personachat(1)
    second_persona = streamer._sample_personachat(1)
    assert first_persona[0][2].startswith("persona 1 answer")
    assert second_persona[0][2].startswith("persona 2 answer")


def test_jsonl_cursors_resume_inside_one_dialogue_record(tmp_path):
    streamer = _streamer(tmp_path)
    pm_dir = streamer.dialog_dir / "personamem"
    npc_dir = streamer.dialog_dir / "npc_dialogue"
    pm_dir.mkdir(parents=True)
    npc_dir.mkdir(parents=True)
    pm_messages = _dialogue_messages("personamem")
    npc_messages = [
        {"role": item["role"], "content": item["content"]}
        for item in _dialogue_messages("npc")
    ]
    (pm_dir / "shared_contexts_32k.jsonl").write_text(
        json.dumps({"conversation": pm_messages}) + "\n", encoding="utf-8")
    (npc_dir / "rpg-quests-dialogue.jsonl").write_text(
        json.dumps({"messages": npc_messages}) + "\n", encoding="utf-8")

    for source, sample in (
            ("personamem", streamer._sample_personamem),
            ("npc_dialogue", streamer._sample_npc_dialogue)):
        first = sample(1)
        second = sample(1)
        assert len(first) == len(second) == 1
        assert "first assistant answer" in first[0][2]
        assert "second assistant answer" in second[0][2]
        assert streamer._line_pair_offsets[source] == 0


def test_streamer_cursor_snapshot_roundtrips_all_offset_dimensions():
    source = _streamer(Path("."))
    source._cornell_helper = SimpleNamespace(_cornell_conv_cursor=11,
                                             _cornell_pair_offset=3)
    source._cursors["oasst2"] = 8
    source._parquet_cursors["ultrachat"].update(file=2, batch=4, row=17, pair=1)
    source._line_pair_offsets["personamem"] = 2
    source._oasst2_pair_offset = 5
    saved = source.export_cursor_state()

    restored = _streamer(Path("."))
    restored._cornell_helper = SimpleNamespace(_cornell_conv_cursor=0,
                                               _cornell_pair_offset=0)
    restored.load_cursor_state(saved)

    assert restored.export_cursor_state() == saved
    saved["parquet"]["ultrachat"]["row"] = -1
    with pytest.raises(ValueError, match="Invalid dialogue cursor"):
        restored.load_cursor_state(saved)


def test_shuffle_rng_is_independent_and_checkpointed():
    source = _streamer(Path("unused"))
    source._rng = random.Random(123)
    state = source.export_cursor_state()
    expected = source._rng.random()
    source._rng.random()
    restored = _streamer(Path("unused"))
    restored.load_cursor_state(state)
    assert restored._rng.random() == expected


def test_corpus_worker_pool_close_is_idempotent():
    class FakePool:
        def __init__(self):
            self.calls = []

        def shutdown(self, **kwargs):
            self.calls.append(kwargs)

    streamer = _streamer(Path("unused"))
    pool = FakePool()
    streamer._pool = pool
    streamer.close()
    streamer.close()
    assert pool.calls == [{"wait": True, "cancel_futures": True}]
    assert streamer._pool is None


def test_single_worker_uses_inline_tokenization_and_remains_open(monkeypatch, tmp_path):
    streamer = _streamer(tmp_path)
    streamer.workers = 1
    streamer._pool = None
    streamer._closed = False
    streamer._rng = random.Random(42)
    streamer._cornell_helper.rejection_counts = lambda: {}
    for name in streamer.ALL_SOURCES:
        setattr(streamer, {
            "ultrachat": "_sample_ultrachat",
            "oasst2": "_sample_oasst2",
            "personachat": "_sample_personachat",
            "personamem": "_sample_personamem",
            "npc_dialogue": "_sample_npc_dialogue",
            "daily_dialog_cornell": "_sample_daily_dialog_cornell",
        }[name], lambda _count, source=name: [(source, "prompt", "response", 1.0)])
    monkeypatch.setattr(
        dialog_streamer, "_bpe_tokenize_raw_pairs_worker",
        lambda batch: [(src, [1, 2, 3, 4], [5, 6, 7, 8, 9], score)
                       for src, _prompt, _response, score in batch])

    pairs, counts, _elapsed = streamer.stream_mixed_dialogue_wave(total_pairs=6)

    assert len(pairs) == 6
    assert sum(counts.values()) == 6
    assert streamer._closed is False


def test_single_worker_close_marks_streamer_closed():
    streamer = _streamer(Path("unused"))
    streamer._pool = None
    streamer._closed = False

    streamer.close()

    assert streamer._closed is True
    with pytest.raises(RuntimeError, match="closed"):
        streamer.stream_mixed_dialogue_wave(total_pairs=0)


def test_legacy_u_slow_migration_only_changes_metaplasticity_shield_state():
    shield_state = {
        "d_dend": 3, "n_cols": 2, "lambda_cons": 0.85,
        "kappa_shield": 18.0, "u_slow": torch.ones((3, 2)),
    }
    unrelated = torch.ones((3, 2))
    payload = {
        "shield_state": shield_state,
        "other_module": {"u_slow": unrelated},
    }

    report = flat.drop_legacy_shield_trace(payload)

    assert report["dropped"] == 1
    assert report["bytes_saved"] == (
        shield_state["d_dend"] * shield_state["n_cols"] * unrelated.element_size()
    )
    assert shield_state["u_slow"].shape == (3,)
    assert torch.count_nonzero(shield_state["u_slow"]) == 0
    assert shield_state["u_slow_semantics"] == "reinforcement_v2"
    assert shield_state["last_migration"]["weights_changed"] is False
    assert payload["other_module"]["u_slow"] is unrelated
