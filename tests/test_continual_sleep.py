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


def test_axis_respects_real_prompt_subspace_and_preserves_centroids():
    x, y = repeated()
    extra = torch.tensor([[.5], [-.5], [-1.], [1.]])
    x = torch.cat((x, extra), dim=1)
    cue = torch.tensor([[0., 0., 1., 0.]])
    axis, report = drift_axis(x, y, 2, cue)
    assert report["constraint_rank"] == 3
    assert (cue @ axis).abs().max() < 1e-6
    assert torch.allclose(axis, torch.tensor([0., 0., 0., 1.]), atol=1e-6)


def test_guard_uses_full_vocabulary_and_halves_a_risky_step():
    from tools.probes.continual.consolidate import guarded_step
    w = torch.tensor([[2., 0., 1.]])
    step, scale, receipt = guarded_step(w, [0], torch.tensor([[-1.]]), 1.,
                                        (torch.ones((1, 1)), [0]), None)
    assert receipt["fraction"] == scale == .5 and receipt["protected"] == 1
    assert step.item() == 1.5 and receipt["min_slack"] == 0


def test_guard_skips_infeasible_update_instead_of_forcing_a_writer():
    from tools.probes.continual.consolidate import guarded_step
    w = torch.tensor([[2., 0., 1.]])
    step, scale, receipt = guarded_step(w, [0], torch.tensor([[-100.]]), 1.,
                                        (torch.ones((1, 1)), [0]), None)
    assert receipt["fraction"] == scale == 0 and step.item() == 2.


def test_calibration_rejects_heldout_before_a_runtime_call():
    from tools.probes.continual.sleep import calibrate
    with pytest.raises(ValueError, match="training prompts"):
        calibrate(None, [SimpleNamespace(split="heldout")]*8, [], {}, None)


def test_calibrated_replay_scores_installed_values_on_each_real_width_row():
    from tools.probes.continual.consolidate import native_scores
    loop, x, y, axis = small()
    with torch.no_grad():
        loop.w_projector.zero_()
        loop.w_projector[0, 0] = 1.
        loop.w_projector[1, 1] = 1.
    origin = loop.w_projector.clone()
    cues = x[:2].mean(0, keepdim=True)
    bank = x.repeat((8, 1))
    row = consolidate(loop, bank, y*8, axis, "joint", (cues, [0]))
    fit = row["fit"]
    actual = fit["installed"]
    full = torch.cat((bank, cues.repeat((2, 1))))
    assert fit["fit_observations"] == len(full)
    scores = native_scores(full, loop.w_projector, axis)
    assert torch.equal(scores, torch.stack([loop.decoder_input(r) @ loop.w_projector for r in full]))
    loss = torch.nn.functional.cross_entropy(scores.double(), torch.tensor(y*8+[0, 0]), reduction="sum")
    assert actual["nll"] == pytest.approx(loss.item())
    assert actual["loss"] == pytest.approx(loss.item() + .05*(loop.w_projector-origin).double().square().sum().item())
    assert actual["unsupported_before"] == actual["unsupported_after"]
    assert set(actual["strongest_unsupported"]) == {2}
    assert fit["calibration"]["margins_after"][0] >= 1.


def test_ordinary_native_ticks_match_update_before_cortical_step():
    from test_scco_integration import reduced
    from tools.probes.continual.sleep import awake_ticks, eligibility
    core = reduced()
    seen = []
    original = core.life.modulator_bundle
    flags = eligibility(core)
    assert all(flags[k] for k in ("core", "life", "loop", "writer"))
    assert awake_ticks(core, 2, flags) == (2, None)

    def sham():
        seen.append((core.chemistry.tick, core.life.previous_load_tick))
        return {"mode": "native"}

    count, change = awake_ticks(core, 3, flags, sham)
    assert seen == [(3, 2)] and change["tick"] == 3 and change["mode"] == "native"
    assert count == 3 and core.chemistry.tick == 5 and core.chemistry.is_awake
    assert change["boundary"]["flags"] == flags == eligibility(core)
    assert core.life.modulator_bundle == original


def test_ordinary_control_abstains_instead_of_forcing_wake_or_learning():
    from test_scco_integration import reduced
    from tools.probes.continual.sleep import awake_ticks, eligibility
    core = reduced()
    flags = eligibility(core)
    core.life.learning_enabled = False
    assert awake_ticks(core, 4, flags, lambda: pytest.fail("unmatched flags")) == (0, None)
    core.life.learning_enabled = True
    core.chemistry.request_sleep()
    assert awake_ticks(core, 4, flags, lambda: pytest.fail("not awake")) == (0, None)


def test_transition_rejects_mismatched_clocks_and_disabled_learner():
    from tools.probes.continual.sleep_audit import check_boundary
    flags = dict(core=True, loop=True, life=True, writer=True, training_active=False,
                 hippocampal_override=None)
    row = dict(tick=40, phase="awake", flags=flags, atp=.8, ado=.2, ach=.6, load=.25, load_source=39)
    check_boundary(row, 40, "awake", flags)
    for mutation in (dict(tick=41), dict(load_source=41), dict(flags={**flags, "loop": False}),
                     dict(phase="nrem"), dict(ado=float("nan"))):
        with pytest.raises(ValueError, match="physiology"):
            check_boundary({**row, **mutation}, 40, "awake", flags)


def evidence(tag):
    import gzip
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "reports/research/native_sleep_stability"
    with gzip.open(root / (tag + ".jsonl.gz"), "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("tag", ["ab", "ba", "anchored", "anchored-ba"])
def test_complete_native_receipts_and_free_trajectory(tag):
    from tools.probes.continual.sleep_audit import audit
    rows = evidence(tag)
    report = audit(rows)
    assert report["duration"] == 3000 and report["training_ticks"] == 600
    calibrated = tag.startswith("anchored")
    assert report["matched_awake_complete"] == calibrated
    assert (report["paired"] is not None) == calibrated
    assert report["release_permitted"] is False
    assert report["seed"] == 1877
    assert not report["source"]["source_checkout_tracked_dirty"]
    first = report["panels"]["first"]["families"][report["order"][0]]
    assert len(first["exact"]) == 8 and len(first["heldout"]) == 4
    if calibrated:
        assert all(pair["same_intervention"] for pair in report["paired"].values())

        def early(records):
            return [r["row"] for r in records if r["stage"] == "free"
                    and r["label"] in ("first", "before")]
        assert early(rows) == early(evidence(report["order"].lower()))


def test_rejects_relabelled_calibration_and_advanced_wake_clock():
    from tools.probes.continual.sleep_audit import audit
    rows = evidence("anchored")
    calibration = next(r for r in rows if r["stage"] == "calibration")
    calibration["records"][0]["split"] = "heldout"
    with pytest.raises(ValueError, match="calibration onset"):
        audit(rows)
    calibration["records"][0]["split"] = "train"
    ordinary = next(r for r in rows if r["stage"] == "ordinary")
    ordinary["change"]["tick"] += 1
    with pytest.raises(ValueError, match="ordinary clock"):
        audit(rows)


def test_rejects_replay_counter_and_installed_fit_tampering():
    from tools.probes.continual.sleep_audit import audit
    rows = evidence("anchored")
    replay = next(r for r in rows if r["stage"] == "wake" and r["label"] == "replay")
    replay["sleep"]["bout_events"] += 1
    with pytest.raises(ValueError, match="tagged replay"):
        audit(rows)
    replay["sleep"]["bout_events"] -= 1
    fit = replay["change"]["fit"]
    fit["installed"]["unsupported_after"] = "0"*64
    with pytest.raises(ValueError, match="installed FP32"):
        audit(rows)
