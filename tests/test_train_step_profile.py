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


@pytest.mark.parametrize("advance", [0, 7])
def test_record_cost_uses_clock_delta_and_handles_blocked_wave(advance):
    from types import SimpleNamespace
    from tools.probes.train_step_profile import profile_record
    from ziwago.app.data import TokenizedDialogPair
    chemistry = SimpleNamespace(phase="awake", tick=37)

    def wave(pairs, wave_idx):
        assert len(pairs) == 1 and wave_idx == 1
        chemistry.tick += advance
        return dict(spiking_token_updates=int(advance > 0), spiking_eventless_tokens=1)

    core = SimpleNamespace(chemistry=chemistry, encode_text=lambda text: list(text.encode()),
                           train_wave_with_neuromodulator_reward=wave)
    row = profile_record(core, dict(prompt="ask", response="x", source="public"), TokenizedDialogPair)
    assert row["ticks"] == advance and row["eventless"] == 1
    assert row["spiking_updates"] == int(advance > 0)
    assert row["prompt_tokens"] == 3 and row["response_tokens"] == 1
    assert row["seconds_per_tick"] == (row["seconds"] / advance if advance else None)


def test_invalid_record_rejected_before_model_construction(tmp_path, monkeypatch, capsys):
    import sys
    from tools.probes.train_step_profile import main
    path = tmp_path / "lesson.jsonl"
    path.write_text('{"prompt": 4}', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["profile", "--curriculum", str(path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "record 0 requires strings" in capsys.readouterr().err
