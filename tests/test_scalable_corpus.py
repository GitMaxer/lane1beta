from __future__ import annotations

import json

import pytest

from ziwago.app.scalable_corpus import records


def _write(path, rows):
    path.write_bytes(b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        for row in rows
    ))


def _row(prompt, answer, group):
    return {"prompt": prompt, "answer": answer, "group": group}


def test_splits_partition_groups_without_leakage_and_shards_reassemble(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write(path, [_row(f"prompt {i}", f"answer {i}", f"group-{i}")
                  for i in range(40)])
    train = list(records(path, split="train"))
    heldout = list(records(path, split="heldout"))
    assert train and heldout
    assert {r.key for r in train}.isdisjoint({r.key for r in heldout})

    for split, expected in (("train", train), ("heldout", heldout)):
        shards = [list(records(path, split=split, rank=i, world=4))
                  for i in range(4)]
        joined = [r for shard in shards for r in shard]
        assert sorted(r.key for r in joined) == sorted(r.key for r in expected)
        assert len({r.key for r in joined}) == len(joined)


def test_resume_cursor_is_next_line_byte_offset_after_unicode(tmp_path):
    path = tmp_path / "unicode.jsonl"
    _write(path, [_row("café", "你好", "g1"), _row("naïve", "résumé", "g1")])
    all_rows = list(records(path, split="train"))
    assert len(all_rows) == 2
    first, second = all_rows
    assert first.cursor == len((json.dumps(_row("café", "你好", "g1"),
                                  ensure_ascii=False) + "\n").encode("utf-8"))
    resumed = list(records(path, split="train", start=first.cursor))
    assert [r.key for r in resumed] == [second.key]
    assert resumed[0].cursor == path.stat().st_size


def test_dolly_normalizes_prompt_for_group_key_and_sharding(tmp_path):
    path = tmp_path / "dolly.jsonl"
    _write(path, [
        {"instruction": "  What is 2 + 2? ", "context": "", "response": "4"},
        {"instruction": "What is 2 + 2?", "context": "", "response": "four"},
    ])
    all_rows = list(records(path, split="train"))
    assert len(all_rows) == 2
    assert all(r.key == all_rows[0].key for r in all_rows)
    assert sorted(r.key for rank in range(3)
                  for r in records(path, split="train", rank=rank, world=3)) == sorted(
                      r.key for r in all_rows)


@pytest.mark.parametrize("kwargs", [
    {"split": "validation"}, {"split": "train", "rank": -1},
    {"split": "train", "world": 0}, {"split": "train", "rank": 2, "world": 2},
    {"split": "train", "start": 1},
])
def test_rejects_invalid_split_shard_and_midline_cursor(tmp_path, kwargs):
    path = tmp_path / "one.jsonl"
    _write(path, [_row("prompt", "answer", "g")])
    with pytest.raises(ValueError):
        list(records(path, **kwargs))


@pytest.mark.parametrize("row", [
    {"prompt": "", "answer": "answer", "group": "g"},
    {"prompt": "prompt", "answer": "  ", "group": "g"},
    {"instruction": " ", "context": "", "response": "answer"},
    {"instruction": "prompt", "context": "", "response": ""},
])
def test_rejects_empty_prompt_or_answer(tmp_path, row):
    path = tmp_path / "empty.jsonl"
    _write(path, [row])
    with pytest.raises(ValueError):
        list(records(path, split="train"))
