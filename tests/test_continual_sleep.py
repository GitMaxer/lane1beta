"""CPU checks for bounded replay, clocked admission and sleep comparisons."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tools.probes.continual.consolidate import (
    RecordingPolicy, Trace, consolidate, drift_axis, training_matrix,
)
from tools.probes.continual.sleep import MODES, finish_sleep
from test_wave36_prediction_provenance import fixture
from ziwago.cortex.spiking_language import SpikingLanguageLoop, _PREDICTIONS


def repeated():
    x = torch.tensor([[2., 0., 1.], [2., 0., -1.], [0., 1., -2.], [0., 1., 2.]])
    return x, [0, 0, 1, 1]


def test_drift_removes_variation_and_keeps_each_target_mean():
    x, y = repeated()
    axis, info = drift_axis(x, y, 2)
    assert torch.allclose(axis, torch.tensor([0., 0., 1.]))
    assert info["centroid_leak_max"] == 0 and info["within_variance_fraction"] == 1
    projected = x - (x @ axis)[:, None] * axis
    for i in (0, 2):
        assert torch.equal(projected[i], projected[i+1])
        assert torch.equal(projected[i], x[i:i+2].mean(0))


def test_drift_abstains_on_missing_variation_and_mixed_targets():
    x, y = repeated()
    with pytest.raises(ValueError, match="independent drift"):
        drift_axis(x[:, :2], y, 2)
    with pytest.raises(ValueError, match="mixed targets"):
        drift_axis(x, [0, 1, 0, 1], 2)


def test_trace_selection_balanced_latest_and_excludes_heldout_and_silence():
    cases = [SimpleNamespace(key="old", split="train", target=0),
             SimpleNamespace(key="held", split="heldout", target=1)]
    history = [Trace("old", slot, 2*slot, i, torch.ones(3)*i)
               for i, slot in enumerate([0, 1, 0, 1, 0], 1)]
    x, y, count, ids = training_matrix(history, cases, 2)
    assert count == 2 and y == [0, 0, 2, 2] and ids == [3, 5, 2, 4]
    assert x[:, 0].tolist() == ids
    for bad in (dict(key="held"), dict(token=1), dict(tick=2),
                dict(read=torch.zeros(3)), dict(read=torch.full((3,), torch.nan))):
        with pytest.raises(ValueError):
            training_matrix(history[:-1] + [replace(history[-1], **bad)], cases, 2)
    with pytest.raises(ValueError, match="insufficient"):
        training_matrix(history[:3], cases, 2)


def test_record_only_bound_native_awake_credit():
    _, out, loop = fixture()
    policy = RecordingPolicy(101)
    lesson = SimpleNamespace(key="train", target=102, split="train")
    policy.prepare([lesson]*12)
    call = policy.wrap(loop, False)
    with pytest.raises(RuntimeError, match="unmatched"):
        call(out, 101, loop.token_ids, task_modulation=1., modulators={})
    assert not policy.traces and loop in _PREDICTIONS
    call(out, 102, loop.token_ids, task_modulation=1., modulators={})
    assert len(policy.traces) == 1 and policy.traces[0].token == 102
    assert policy.traces[0].tick == out.zone_event_frames[-1].tick_id
    assert not policy.traces[0].read.requires_grad and loop not in _PREDICTIONS


def small():
    m, _, _ = fixture()
    loop = SpikingLanguageLoop(m, seed=13)
    loop.ensure_tokens(range(8))
    x, y = repeated()
    reads = torch.nn.functional.pad(x, (0, loop.d_features-3))
    axis, _ = drift_axis(reads, y, 2)
    return loop, reads, y, axis


@pytest.mark.parametrize("mode", MODES)
def test_four_arms_preserve_unseen_columns_and_obey_norm_bound(mode):
    loop, x, y, axis = small()
    before = loop.w_projector.clone()
    row = consolidate(loop, x, y, axis, mode)
    assert torch.equal(loop.w_projector[:, 2:], before[:, 2:])
    assert (getattr(loop, "decoder_axis", None) is not None) == (mode in ("axis", "joint"))
    if mode in ("replay", "joint"):
        assert not torch.equal(loop.w_projector, before)
        fit = row["fit"]
        assert fit["loss_after"] < fit["loss_before"] and fit["unsupported_columns_preserved"] == 6
        assert torch.allclose((loop.w_projector-before).norm(), torch.tensor(fit["applied_norm"]))
        assert 0 < fit["applied_norm"] <= fit["cap"] + 1e-6
    else:
        assert torch.equal(loop.w_projector, before) and row["fit"] is None


def test_failed_fit_and_existing_axis_fail_before_installation():
    loop, x, y, axis = small()
    before = loop.w_projector.clone()
    with patch("tools.probes.continual.consolidate.frozen_competitor_fit", side_effect=ValueError("fit")):
        with pytest.raises(ValueError, match="fit"):
            consolidate(loop, x, y, axis, "joint")
    assert torch.equal(loop.w_projector, before) and getattr(loop, "decoder_axis", None) is None
    loop.set_decoder_axis(axis)
    with pytest.raises(ValueError, match="projector"):
        consolidate(loop, x, y, axis, "joint")


def test_no_intervention_on_incomplete_sleep_and_hook_is_restored():
    original = lambda *a: None
    core = SimpleNamespace(external_sleep_phase_fn=original)
    runtime = SimpleNamespace(core_organism=core, sleep_cycle=lambda **k: {"completed": False})
    with pytest.raises(RuntimeError, match="sleep did not complete"):
        finish_sleep(runtime, "joint", lambda _: pytest.fail("unexpected update"), 1)
    assert core.external_sleep_phase_fn is original


def test_real_sleep_boundary_follows_native_sws_and_restores_callback():
    from test_scco_integration import reduced
    from ziwago.organism_core import ZiwagoOrganism
    core = reduced()
    cfg = core.chemistry.physiology_cfg
    cfg.nrem_min_ms, cfg.rem_duration_ms = 8., 4.
    core.dendritic_plateau_readout = SimpleNamespace(w_dend_out=torch.zeros(2, 1), col_to_tok={})
    core.execute_sws_ca3_apoptotic_pole_sanitization = lambda: {}
    runtime = object.__new__(ZiwagoOrganism)
    runtime.core_organism = core
    runtime.evaluation_depth = 0
    runtime._rem_dream = lambda: {}
    original = runtime._on_sleep_phase
    core.external_sleep_phase_fn = original
    first = runtime.sleep_cycle(requested=True, max_ticks=7)
    assert not first["completed"] and core.chemistry.phase == "nrem"
    calls = []

    def observe(mode):
        calls.append((mode, core.chemistry.phase, core.chemistry.tick))
        assert "cortical_sws_consolidation" in core.life.sleep_report
        return {}

    change, report = finish_sleep(runtime, "native", observe, 32)
    assert calls == [("native", "rem", 8)] and change["tick"] == 8
    assert report["nrem_ticks"] == 7 and report["sws"]["edges_sprouted"] == 0
    assert core.chemistry.is_awake and core.chemistry.tick == 12
    assert core.external_sleep_phase_fn is original


def test_audit_rejects_replaced_training_tick_and_heldout_label():
    from tools.probes.continual.sleep_audit import check_memory
    groups = {i: [(2*i+1, i), (2*i+2, i)] for i in range(16)}
    bank = dict(repeats=2, read_count=32, selected=list(range(1, 33)),
                targets=[i//2 for i in range(32)], centroid_leak_max=0.,
                within_variance_fraction=.5)
    check_memory(bank, groups)
    for field in ("selected", "targets"):
        with pytest.raises(ValueError, match="chronology"):
            check_memory({**bank, field: [123] + bank[field][1:]}, groups)


def test_audit_refuses_tail_loss_and_wrong_projector():
    from tools.probes.continual.sleep_audit import audit, check_change
    with pytest.raises(ValueError, match="expected start"):
        audit([])
    change = dict(mode="native", axis=False, axis_sha256=None, before="w", after="v", fit=None)
    with pytest.raises(ValueError, match="unexpected replay write"):
        check_change(change, "native", {}, "w", "v")
    change.update(axis=True)
    with pytest.raises(ValueError, match="intervention"):
        check_change(change, "native", {}, "w", "v")
