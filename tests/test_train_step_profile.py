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


def test_fresh_profiler_constructor_and_cleanup(tmp_path, monkeypatch, capsys):
    """Fake public constructor only: no model or external state is accessed."""
    import json
    import sys
    from types import SimpleNamespace
    from tools.probes.train_step_profile import main

    p = tmp_path / "public.jsonl"
    p.write_text('{"source":"public","prompt":"x","response":"y"}\ninvalid\n', encoding="utf-8")
    root = tmp_path / "assets"
    actions = []
    chemistry = SimpleNamespace(phase="awake", tick=0)

    def wave(pairs, wave_idx):
        assert len(pairs) == 1 and wave_idx == 1 and pairs[0].quality_reward_hint == 2.0
        chemistry.tick += 3
        actions.append("wave")
        return dict(spiking_token_updates=1, spiking_eventless_tokens=0, dendritic_pairs_trained=1)

    core = SimpleNamespace(chemistry=chemistry, encode_text=lambda x: list(x.encode()),
                           train_wave_with_neuromodulator_reward=wave,
                           spiking_language_loop=SimpleNamespace(w_projector=SimpleNamespace(device="cpu")))

    class FakeAssistant:
        def __init__(self, **kw):
            assert kw == dict(root=root, checkpoint_path=None, workers=1, cpu_threads=1,
                              seed=20261116, runtime_version=20, auto_load_checkpoint=False)
            self.organism = core
            actions.append("construct")

        def __enter__(self):
            actions.append("enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            actions.append(("exit", exc_type))

    fake_torch = SimpleNamespace(set_num_threads=lambda n: actions.append(("threads", n)),
                                 get_num_threads=lambda: 1, __version__="fake")
    monkeypatch.setitem(sys.modules, "ziwago_assistant", SimpleNamespace(ZiwagoBiologicalSNNAssistant=FakeAssistant))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(sys, "argv", ["profile", "--assets", str(root), "--curriculum", str(p), "--records", "1", "--threads", "1"])
    assert main() == 0
    assert actions == [("threads", 1), "construct", "enter", "wave", ("exit", None)]
    text = capsys.readouterr().out.splitlines()
    constructed, record = map(json.loads, text[:2])
    assert constructed["records"] == 1 and constructed["device"] == "cpu"
    assert record["ticks"] == 3 and record["spiking_updates"] == 1 and record["seconds_per_tick"] == record["seconds"] / 3

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic wave failure")

    core.train_wave_with_neuromodulator_reward = fail
    actions.clear()
    with pytest.raises(RuntimeError, match="synthetic wave failure"):
        main()
    assert actions == [("threads", 1), "construct", "enter", ("exit", RuntimeError)]


@pytest.mark.parametrize("prompt", [[], "   "])
def test_invalid_string_record_never_constructs_owner(tmp_path, monkeypatch, prompt):
    import sys
    from types import SimpleNamespace
    from tools.probes.train_step_profile import main
    path = tmp_path / "public.jsonl"
    import json
    path.write_text(json.dumps(dict(source="public", prompt=prompt, response="x")) + "\n", encoding="utf-8")

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid input must fail before construction")

    monkeypatch.setitem(sys.modules, "ziwago_assistant", SimpleNamespace(ZiwagoBiologicalSNNAssistant=forbidden))
    monkeypatch.setattr(sys, "argv", ["profile", "--curriculum", str(path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
