from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

import ziwago.app.tokenizer as tokenizer
from ziwago.app.corpora import PairedDialogueStreamer, StimulusResponsePair
from ziwago.app.curriculum import FOUNDATIONAL_CURRICULUM_EPOCHS
from ziwago.app.data import TokenizedDialogPair


def _bare_streamer(root: Path, extra_path: Path | None = None) -> PairedDialogueStreamer:
    streamer = PairedDialogueStreamer.__new__(PairedDialogueStreamer)
    streamer.root = root
    streamer.data_dir = root / "data"
    streamer.extra_dialog_path = extra_path
    streamer._cornell_lines_map = {}
    streamer._cornell_conv_cursor = 0
    streamer._cornell_pair_offset = 0
    streamer._parse_rejections = {}
    streamer._encode = lambda _text: [1, 2, 3, 4, 5, 6]
    return streamer


def _extra_record(prompt="What is your favorite place?", response="My favorite place is the quiet garden."):
    return {"prompt": prompt, "response": response}


def _write_jsonl(path: Path, records: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")


def test_tokenized_pair_validates_ids_split_and_unbounded_reward_gain():
    pair = TokenizedDialogPair("foundation", [1, 2], [3], quality_reward_hint=2.4)
    assert pair.quality_reward_hint == 2.4
    assert pair.split == "train"

    for kwargs in (
        {"stimulus_ids": []},
        {"response_ids": []},
        {"stimulus_ids": [True]},
        {"response_ids": [-1]},
        {"stimulus_ids": [1.5]},
        {"split": "heldout"},
        {"quality_reward_hint": float("nan")},
        {"quality_reward_hint": -0.1},
    ):
        values = {"source_dataset": "fixture", "stimulus_ids": [1], "response_ids": [2]}
        values.update(kwargs)
        with pytest.raises(ValueError):
            TokenizedDialogPair(**values)


def test_stimulus_response_pair_rejects_empty_text_or_invalid_ids():
    with pytest.raises(ValueError, match="response_text"):
        StimulusResponsePair("id", "fixture", "hello", " ", [1], [2])
    with pytest.raises(ValueError, match="token IDs"):
        StimulusResponsePair("id", "fixture", "hello", "world", [1], [False])


def test_extra_jsonl_skips_malformed_and_non_object_records(tmp_path, caplog):
    path = tmp_path / "extra.jsonl"
    path.write_text("{malformed}\n[]\n" + json.dumps(_extra_record()) + "\n", encoding="utf-8")
    streamer = _bare_streamer(tmp_path, path)

    pairs = streamer.stream_paired_dialogues(n_pairs=2)

    assert len(pairs) == 1
    assert pairs[0].pair_uid == "extra_extra_000002"
    assert pairs[0].domain == "extra_dialog:extra"
    assert streamer.rejection_counts() == {"JSONDecodeError": 1, "UnexpectedJSONType": 1}
    assert "malformed JSONL record" in caplog.text


@pytest.mark.parametrize("suffix", [".jsonl.gz", ".json"])
def test_extra_json_formats_are_read_and_keep_source_domain(tmp_path, suffix):
    path = tmp_path / f"custom{suffix}"
    record = _extra_record()
    if suffix == ".jsonl.gz":
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    else:
        path.write_text(json.dumps([record]), encoding="utf-8")
    streamer = _bare_streamer(tmp_path, path)

    pairs = streamer.stream_paired_dialogues(n_pairs=2)

    assert len(pairs) == 1
    assert pairs[0].domain == "extra_dialog:custom"


def test_unsupported_extra_format_is_reported(tmp_path, caplog):
    path = tmp_path / "extra.jsonl.gz.backup"
    path.write_text("ignored", encoding="utf-8")
    streamer = _bare_streamer(tmp_path, path)

    assert streamer.stream_paired_dialogues(n_pairs=2) == []
    assert streamer.rejection_counts()["UnsupportedExtraFormat"] == 1
    assert "expected .json, .jsonl, or .jsonl.gz" in caplog.text


def test_missing_cornell_parquet_warns_when_conversations_exist(tmp_path, caplog):
    conv = tmp_path / "data" / "cornell" / "movie_conversations.txt"
    conv.parent.mkdir(parents=True)
    conv.write_text("", encoding="latin-1")
    streamer = _bare_streamer(tmp_path)

    streamer._load_cornell_lines_index()

    assert streamer.rejection_counts()["MissingCornellLinesParquet"] == 1
    assert "all Cornell pairs will be skipped" in caplog.text


def test_cornell_cursor_resumes_inside_conversation_and_can_reset(tmp_path):
    conv = tmp_path / "data" / "cornell" / "movie_conversations.txt"
    conv.parent.mkdir(parents=True)
    conv.write_text(
        "u0 +++$+++ u1 +++$+++ M +++$+++ ['L0', 'L1', 'L2', 'L3']\n",
        encoding="latin-1",
    )
    streamer = _bare_streamer(tmp_path)
    streamer._cornell_lines_map = {
        f"L{i}": f"utterance {i} contains enough words to pass pair filters"
        for i in range(4)
    }

    turns = [streamer.stream_paired_dialogues(n_pairs=1)[0] for _ in range(3)]

    assert [(p.pair_uid) for p in turns] == [
        "cornell_pair_L0_L1", "cornell_pair_L1_L2", "cornell_pair_L2_L3"]
    assert streamer._cornell_conv_cursor == 1
    assert streamer._cornell_pair_offset == 0
    streamer.reset()
    assert streamer.stream_paired_dialogues(n_pairs=1)[0].pair_uid == "cornell_pair_L0_L1"


def test_corpora_encoder_handles_unicode_and_empty_text(monkeypatch, tmp_path):
    vocab = {symbol: token_id for token_id, symbol in enumerate(tokenizer._GPT2_BYTE_ENCODER.values())}
    monkeypatch.setattr(tokenizer, "_WORKER_VOCAB", vocab)
    monkeypatch.setattr(tokenizer, "_WORKER_MERGES", {})
    monkeypatch.setattr(tokenizer, "_WORKER_CACHE", {})
    streamer = _bare_streamer(tmp_path)
    streamer._encode = PairedDialogueStreamer._encode.__get__(
        streamer, PairedDialogueStreamer)

    assert streamer._encode("Привет café")
    assert streamer._encode(" \t\n") == []


def test_bpe_missing_worker_is_explicit_and_merge_ranks_start_at_zero(monkeypatch, tmp_path):
    monkeypatch.setattr(tokenizer, "_WORKER_VOCAB", None)
    monkeypatch.setattr(tokenizer, "_WORKER_MERGES", None)
    with pytest.raises(RuntimeError, match="BPE worker is not initialized"):
        tokenizer._worker_bpe_state()
    streamer = _bare_streamer(tmp_path)
    streamer._encode = PairedDialogueStreamer._encode.__get__(
        streamer, PairedDialogueStreamer)
    with pytest.raises(RuntimeError, match="BPE worker is not initialized"):
        streamer._encode("nonempty")
    assert streamer._encode(" \t ") == []
    with pytest.raises(ValueError, match="BPE vocabulary is missing token"):
        tokenizer._bpe_encode_piece("?", {"!": 0}, {}, {})

    vocab_path = tmp_path / "vocab.json"
    merges_path = tmp_path / "merges.txt"
    vocab_path.write_text(json.dumps({"a": 0}), encoding="utf-8")
    merges_path.write_text("#version: 0.2\n\na b\nb c\n", encoding="utf-8")
    tokenizer._init_bpe_worker(str(vocab_path), str(merges_path))
    assert tokenizer._WORKER_MERGES == {("a", "b"): 0, ("b", "c"): 1}


def test_curriculum_is_a_finite_five_stage_bootstrap_syllabus():
    assert FOUNDATIONAL_CURRICULUM_EPOCHS == (1, 2, 3, 4, 5)
