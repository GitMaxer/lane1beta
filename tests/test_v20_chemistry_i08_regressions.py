"""Focused regression coverage for v20 global-chemistry findings I08."""
from __future__ import annotations

from pathlib import Path
import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig


def test_adaptive_dwell_reads_reward_trace_after_existing_last_tick():
    core = tiny_core()
    life = core.life
    life.last_tick = {"da_tonic": 0.5, "da_phasic": 0.0}

    core.chemistry.reward(1.0)
    report = life.allocate_dwell_budget(core, 0.5)

    assert report["da_phasic"] == pytest.approx(core.chemistry.s.da_phasic)
    assert report["da_phasic"] == pytest.approx(0.05)
    assert report["da_phasic_source"] == "current_reward_trace_before_cortical_tick"


@pytest.mark.parametrize("kwargs", [
    {"ne_baseline": 0.0},
    {"da_tonic_target": 3.0},
    {"ne_baseline": 1.4, "ne_novelty_gain": 0.7},
    {"ach_baseline": 1.5, "ach_attention_gain": 0.6},
    {"ht_target": 2.1},
    {"cort_baseline": 1.4, "cort_stress_gain": 0.7},
    {"ecb_target_max": 1.3},
])
def test_physiology_rejects_targets_outside_existing_consumer_ranges(kwargs):
    with pytest.raises(ValueError):
        PhysiologyConfig(**kwargs)


def test_restore_normalizes_v20_signed_da_trace_with_migration_report():
    chemistry = OrganismPhysiology(1)
    chemistry.s.da_phasic = float("inf")

    report = chemistry.normalize_restored_state()

    assert chemistry.s.da_phasic == 0.0
    assert report["da_phasic"] == {
        "raw": float("inf"), "clamped": 0.0,
        "low": -2.0, "high": 2.0,
    }
    chemistry.s.da_phasic = 0.2
    assert chemistry.normalize_restored_state() == {}
    delattr(chemistry.s, "da_phasic")  # v19 snapshot without the v20 trace
    legacy_report = chemistry.normalize_restored_state()
    assert chemistry.s.da_phasic == 0.0
    assert legacy_report["da_phasic"]["source"] == "legacy_state_default"


def test_chemistry_off_clears_stale_volume_fields_before_cortical_forward():
    core = tiny_core()
    life = core.life
    columns = core.moe_cortex.columns
    for column in columns:
        column._no_ltp_field = torch.ones(column.w_ff.n_pre)
        column._vol_eject = torch.ones(column.w_rec.n_post)
    core.chemistry_actuation_enabled = False

    original_step = core.moe_cortex.step

    def assert_fields_are_disabled(*args, **kwargs):
        assert all(column._no_ltp_field is None for column in columns)
        assert all(column._vol_eject is None for column in columns)
        return original_step(*args, **kwargs)

    with patch.object(core.moe_cortex, "step", side_effect=assert_fields_are_disabled):
        life.tick(core, torch.full((64,), 0.1))

    assert all(column._no_ltp_field is None for column in columns)
    assert all(column._vol_eject is None for column in columns)


def test_crh_e2_context_reaches_column_bcm_threshold_and_off_resets_it():
    core = tiny_core()
    life = core.life
    core.life.xchem.l.crh = 1.2
    core.life.xchem.l.e2 = 0.1

    life.tick(core, torch.full((64,), 0.1))
    active = core.moe_cortex._last_active_ids
    assert active
    for cid in active:
        column = core.moe_cortex.columns[cid]
        shift = float(column._mod_ctx["theta_ltp_shift"])
        assert shift == pytest.approx(life.xchem.theta_ltp_shift())
        vol_h2s = getattr(column, "_vol_h2s", None)
        for synapse in (column.w_ff, column.w_fb, column.w_rec):
            expected = (synapse.cfg.theta_m0 + column._bcm_post_activity
                        + shift - 0.2 * 0.0)
            if torch.is_tensor(vol_h2s):
                expected = torch.full(
                    (synapse.n_post,), synapse.cfg.theta_m0
                    + column._bcm_post_activity + shift,
                    device=synapse.w_slow.device,
                    dtype=torch.float32) - 0.2 * vol_h2s.detach().float().to(
                        synapse.w_slow.device)
            torch.testing.assert_close(
                synapse.theta_m if torch.is_tensor(synapse.theta_m)
                else torch.tensor(synapse.theta_m),
                expected if torch.is_tensor(expected)
                else torch.tensor(expected),
            )

    core.chemistry_actuation_enabled = False
    life.tick(core, torch.full((64,), 0.1))
    for cid in core.moe_cortex._last_active_ids:
        column = core.moe_cortex.columns[cid]
        for synapse in (column.w_ff, column.w_fb, column.w_rec):
            if torch.is_tensor(synapse.theta_m):
                expected = torch.full(
                    (synapse.n_post,),
                    synapse.cfg.theta_m0 + column._bcm_post_activity,
                    dtype=synapse.theta_m.dtype,
                    device=synapse.theta_m.device)
                torch.testing.assert_close(synapse.theta_m, expected)
            else:
                assert synapse.theta_m == pytest.approx(
                    synapse.cfg.theta_m0 + column._bcm_post_activity)


def test_sws_moecortex_forwards_measured_microglia_gain_to_column_pruning():
    core = tiny_core()
    core.life.xchem.l.atp_ext = 2.0
    microglia_boost = core.life.xchem.microglial_prune_boost()
    assert microglia_boost == pytest.approx(1.75)
    observed = []
    patches = []
    for column in core.moe_cortex.columns:
        original = column.consolidate

        def capture(*args, _original=original, **kwargs):
            observed.append(kwargs.get("microglia_boost"))
            return _original(*args, **kwargs)

        patches.append(patch.object(column, "consolidate", side_effect=capture))
    with ExitStack() as stack:
        for item in patches:
            stack.enter_context(item)
        result = core.moe_cortex.consolidate_sws(microglia_boost=microglia_boost)

    assert observed and all(value == pytest.approx(microglia_boost) for value in observed)
    assert result["microglia_boost"] == pytest.approx(microglia_boost)
    assert result["pruning_enabled"] is True
    assert result["sprouting_enabled"] is False


@pytest.mark.parametrize("chemistry_enabled", [True, False])
def test_sleep_transition_passes_atp_gain_only_when_chemistry_is_enabled(chemistry_enabled):
    from ziwago.organism_core import ZiwagoOrganism

    core = tiny_core()
    core.chemistry_actuation_enabled = chemistry_enabled
    core.life.xchem.l.atp_ext = 2.0
    core.life.last_tick = {"tick": 17}
    core.life.sleep_report = {
        "hippocampus_swr_gate": {"swr_attempted": True, "last_sample": {}}
    }
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.core_organism = core

    with patch.object(
            core.moe_cortex, "consolidate_sws",
            wraps=core.moe_cortex.consolidate_sws) as consolidate:
        with patch.object(organism, "_rem_dream", return_value={"status": "test"}):
            organism._on_sleep_phase("nrem", "rem")

    expected_gain = core.life.xchem.microglial_prune_boost() if chemistry_enabled else 1.0
    assert consolidate.call_args.kwargs["microglia_boost"] == pytest.approx(expected_gain)
    source = core.life.sleep_report["cortical_sws_consolidation"]["microglial_pruning_source"]
    assert source["enabled"] is chemistry_enabled
    assert source["source_tick"] == (17 if chemistry_enabled else None)
