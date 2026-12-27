"""Round03: frozen chemistry-reference admission and real TDR consumer."""
from copy import deepcopy

import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree


def initialized_core():
    core = tiny_core()
    core._neuromod_reference = dict(core._raw_neuromod_gains())
    return core


def chemistry_and_reference_digest(core):
    return data_sha256({"chemistry": export_runtime_tree(core.chemistry),
                        "reference": core._neuromod_reference})


@pytest.mark.parametrize("axis,bad", [("ach", float("nan")), ("ne", float("inf")),
                                      ("da", -.1), ("ht", 2.1),
                                      ("ne", "0.3"), ("ach", True)])
def test_invalid_actual_chemistry_cannot_become_finite_nominal_actuator(axis, bad):
    core = initialized_core()
    setattr(core.chemistry.s, axis, bad)
    before = chemistry_and_reference_digest(core)
    with pytest.raises(ValueError, match=axis):
        core.neuromodulatory_gains()
    assert chemistry_and_reference_digest(core) == before


@pytest.mark.parametrize("channel,bad", [("retrieval_budget_gain", 0.),
                                          ("retrieval_budget_gain", float("nan")),
                                          ("readout_gain", -1.), ("cortical_gain", 2.5),
                                          ("pc_gain", 1e-300),
                                          ("threshold_shift", float("inf")),
                                          ("eos_bias", .31), ("eos_bias", False),
                                          ("pc_gain", "1.0")])
def test_corrupt_frozen_reference_is_rejected_not_silently_normalized(channel, bad):
    core = initialized_core()
    core._neuromod_reference[channel] = bad
    before = chemistry_and_reference_digest(core)
    with pytest.raises(ValueError, match=channel):
        core.neuromodulatory_gains()
    assert chemistry_and_reference_digest(core) == before


def test_partial_reference_cannot_silence_ne_response_and_erase_prior_tdr_receipt():
    core = initialized_core()
    core.chemistry.s.ne = .6
    core.tdr_candidate_budget = 8
    core.tdr_pool_a = core.tdr_pool_b = 4
    for token_id in range(1, 17):
        core.dendritic_plateau_readout._ensure_token_col(token_id)
    query = torch.nn.functional.normalize(torch.arange(64, dtype=torch.float32), dim=0)
    proposals = core._language_tdr_context_scores(query, [], {})
    receipt = core._last_tdr_report
    receipt_before = deepcopy(receipt)
    assert receipt["budget_gain"] == 1.25 and receipt["budget"] == 10
    assert set(proposals) == {12, 13, 14, 15, 16}
    del core._neuromod_reference["retrieval_budget_gain"]
    state_before = chemistry_and_reference_digest(core)
    with pytest.raises(RuntimeError, match="retrieval_budget_gain"):
        core._language_tdr_context_scores(query, [], {})
    assert core._last_tdr_report is receipt and receipt == receipt_before
    assert chemistry_and_reference_digest(core) == state_before


def test_invalid_reference_through_native_generation_restores_exact_anchor():
    core = initialized_core()
    for token_id in range(1, 17):
        core.dendritic_plateau_readout._ensure_token_col(token_id)
    core.spiking_language_loop.ensure_tokens(core.dendritic_plateau_readout.col_to_tok)
    core._neuromod_reference["retrieval_budget_gain"] = 0.
    before = data_sha256(core.export_runtime_state())
    for _ in range(2):
        with pytest.raises(ValueError, match="retrieval_budget_gain"):
            core.pure_neural_generate_response("neurons integrate sensory signals", max_tokens=4)
        assert data_sha256(core.export_runtime_state()) == before


def test_corrupt_existing_reference_blocks_explicit_migration_before_other_writes():
    core = initialized_core()
    core._neuromod_reference["readout_gain"] = 0.
    core.chemistry.s.ach = 2.1  # unrelated legacy axis that migration normally clamps
    before = data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError, match="readout_gain"):
        core.apply_restore_migrations()
    assert data_sha256(core.export_runtime_state()) == before
    assert core.chemistry.s.ach == 2.1


def test_nonmapping_reference_is_not_a_legacy_missing_calibration():
    core = initialized_core()
    core._neuromod_reference = "invalid data"
    before = data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError, match="reference"):
        core.apply_restore_migrations()
    assert data_sha256(core.export_runtime_state()) == before


def test_explicit_migration_backfills_only_missing_channels_and_reports_source():
    core = initialized_core()
    original = core._neuromod_reference.copy()
    core.chemistry.s.ne = .6
    del core._neuromod_reference["retrieval_budget_gain"]
    report = core.apply_restore_migrations()
    assert report["neuromod_reference"]["initialized_channels"] == ["retrieval_budget_gain"]
    assert report["neuromod_reference"]["source"] == "restored_current_chemistry_state"
    assert report["neuromod_reference"]["weights_changed"] is False
    assert core._neuromod_reference["retrieval_budget_gain"] == 1.25
    assert all(core._neuromod_reference[k] == v for k,v in original.items()
               if k != "retrieval_budget_gain")
    assert core.neuromodulatory_gains()["retrieval_budget_gain"] == 1.


def test_exact_reference_neutrality_and_state_dependent_response_positive_control():
    core = initialized_core()
    # Calibrate a deliberate but legal non-nominal operating point, not just
    # the built-in .5/.3 baseline. Data are explicitly frozen by the caller.
    core.chemistry.s.ne = .61
    core.chemistry.s.ach = .42
    core.chemistry.s.da = .7
    core.chemistry.s.ht = .22
    core._neuromod_reference = dict(core._raw_neuromod_gains())
    before = chemistry_and_reference_digest(core)
    neutral = core.neuromodulatory_gains()
    assert neutral == {"cortical_gain": 1., "readout_gain": 1., "pc_gain": 1.,
                       "retrieval_budget_gain": 1., "threshold_shift": 0., "eos_bias": 0.}
    assert chemistry_and_reference_digest(core) == before
    core.chemistry.s.ne = 1.2
    changed = core.neuromodulatory_gains()
    assert changed["retrieval_budget_gain"] > 1.
    assert changed["cortical_gain"] > 1.
    assert changed["threshold_shift"] > 0.
    assert changed["readout_gain"] == changed["pc_gain"] == 1.


def test_zero_additive_baseline_is_valid_and_not_recalibrated():
    core = initialized_core()
    assert core._neuromod_reference["eos_bias"] == 0.
    core._neuromod_reference["threshold_shift"] = 0.
    before = chemistry_and_reference_digest(core)
    assert core.neuromodulatory_gains()["threshold_shift"] == .004
    assert core.neuromodulatory_gains()["eos_bias"] == 0.
    assert chemistry_and_reference_digest(core) == before
