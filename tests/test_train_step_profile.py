"""The small profiler must not parse the entire training corpus."""
import pytest

from tools.probes.train_step_profile import load_records


def test_read_only_requested_nonempty_prefix(tmp_path):
    p = tmp_path / "input.jsonl"
    p.write_text('\n{"prompt":"цвет"}\n \n{"prompt":"second"}\ninvalid\n', encoding="utf-8")
    assert load_records(p, 2) == [{"prompt": "цвет"}, {"prompt": "second"}]
    with pytest.raises(ValueError):
        load_records(p, 3)


@pytest.mark.parametrize("limit", [0, -1, True])
def test_bad_limit_rejected_before_io(tmp_path, limit):
    with pytest.raises(ValueError, match="positive"):
        load_records(tmp_path / "absent", limit)


def test_empty_curriculum(tmp_path):
    p = tmp_path / "empty"
    p.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_records(p, 1)
