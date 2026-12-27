from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from ziwago.config import AttentionSchemaCfg
from ziwago.consciousness.attention_schema import AttentionSchema
from ziwago.organism.integrated import (
    IntegrationConfig,
    IntegratedOrganism,
    compress_population_for_workspace,
)


def test_ast_target_is_not_part_of_its_predictive_features():
    cfg = AttentionSchemaCfg(d_schema=8, n_modules=5)
    left = AttentionSchema(cfg, seed=41)
    right = AttentionSchema(cfg, seed=41)

    left_out = left.step(0.3, 0.2, 0.4, 0.7, actual_focus=0, learn=False)
    right_out = right.step(0.3, 0.2, 0.4, 0.7, actual_focus=4, learn=False)

    torch.testing.assert_close(left.state, right.state)
    torch.testing.assert_close(left_out.probability, right_out.probability)
    assert left.state[4].item() == 0.0
    assert right.state[4].item() == 0.0


def test_ast_rejects_fractional_supervision_before_learning():
    ast = AttentionSchema(AttentionSchemaCfg(d_schema=8, n_modules=5), seed=41)
    state_before = ast.state.clone()
    weights_before = ast.w_pred.clone()

    with pytest.raises(TypeError, match="actual_focus"):
        ast.step(0.3, 0.2, 0.4, 0.7, actual_focus=1.9, learn=True)

    torch.testing.assert_close(ast.state, state_before)
    torch.testing.assert_close(ast.w_pred, weights_before)


@pytest.mark.parametrize(
    "cfg,margin",
    [
        (AttentionSchemaCfg(d_schema=8, n_modules=6), 3.0),
        (AttentionSchemaCfg(d_schema=8, n_modules=5), float("nan")),
    ],
)
def test_ast_rejects_invalid_fixed_inventory_or_competition_config(cfg, margin):
    with pytest.raises(ValueError):
        AttentionSchema(cfg, seed=41, competition_margin=margin)


def test_ast_without_observed_focus_does_not_train_a_fabricated_class():
    ast = AttentionSchema(AttentionSchemaCfg(d_schema=8, n_modules=5), seed=43)
    weights_before = ast.w_pred.clone()
    accuracy_before = ast.exp_acc

    out = ast.step(0.2, 0.1, 0.5, 0.6, actual_focus=None, learn=True)

    torch.testing.assert_close(ast.w_pred, weights_before)
    assert ast.exp_acc == accuracy_before
    assert out.report["attention_state"]["supervision_available"] is False
    assert out.report["attention_state"]["schema_loss"] == 0.0


def test_live_integrated_path_reports_ast_supervision_as_unavailable():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())

    core.life.tick(core, torch.ones(64) * 0.2)

    ast_report = core.son_column.organism_reflection["ast"]["attention_state"]
    assert ast_report["supervision_available"] is False
    assert ast_report["schema_loss"] == 0.0
    torch.testing.assert_close(
        core.life.ast_priority,
        torch.full((core.moe_cortex.n_in,), core.son_column.ast.cfg.alpha_ast),
    )


def test_workspace_compression_covers_every_deep_population_coordinate():
    width_in, width_out = 342, 64
    basis = torch.eye(width_in)
    compressed_basis = torch.nn.functional.adaptive_avg_pool1d(
        basis.unsqueeze(1), width_out).squeeze(1)

    assert compressed_basis.shape == (width_in, width_out)
    assert bool((compressed_basis.abs().sum(dim=1) > 0).all())
    torch.testing.assert_close(
        compress_population_for_workspace(torch.ones(width_in), width_out),
        torch.ones(width_out),
    )


def test_pfc_context_uses_only_active_named_pfc_experts():
    life = object.__new__(IntegratedOrganism)
    life.ho = SimpleNamespace(n_in=4)
    non_pfc = SimpleNamespace(
        name="Col0_SYNTAX_BA44",
        _last_s=torch.full((1, 12), 9.0),
        l5_idx=torch.tensor([8, 9, 10, 11]),
    )
    pfc = SimpleNamespace(
        name="Col7_EXECUTIVE_PFC",
        _last_s=torch.arange(12.0).reshape(1, 12),
        l5_idx=torch.tensor([8, 9, 10, 11]),
    )
    core = SimpleNamespace(moe_cortex=SimpleNamespace(columns=[non_pfc, pfc]))
    out = SimpleNamespace(active_expert_ids=[0, 1])

    observed = life._active_pfc_deep_activity(core, out)

    torch.testing.assert_close(observed, torch.tensor([8.0, 9.0, 10.0, 11.0]))


def test_interoception_and_limbic_consume_addressed_pfc_context():
    life = object.__new__(IntegratedOrganism)
    life.intero = SimpleNamespace()
    life.intero.read = lambda states, **kwargs: SimpleNamespace(
        allostatic_drive=0.0, intero_error=0.0, summary={},
        state_vec=torch.zeros(1), captured_pfc=kwargs.get("pfc_spikes"))
    life._last_intero = None
    life.cfg = IntegrationConfig()
    life.n_zones = 0
    life.n_input = 4
    life.l5_feedback = torch.full((6,), 99.0)
    pfc = torch.tensor([0.0, 1.0, 0.0, 1.0])
    chemistry = SimpleNamespace(
        physiology_cfg=None, process_s=0.0, phase="awake", is_awake=True)
    core = SimpleNamespace(
        chemistry=chemistry,
        moe_cortex=SimpleNamespace(columns=[], global_clock_tick=0),
    )
    life._update_interoception(core, SimpleNamespace(active_expert_ids=[]),
                               plastic=False, pfc_feedback=pfc)
    assert torch.equal(life._last_intero.captured_pfc, pfc)

    captured = {}
    def limbic_step(_relay, signal, **_kwargs):
        captured["signal"] = signal
        return SimpleNamespace(valence=0.0)
    # Match the current limbic owner's physical preceding-context contract.
    life.limbic = SimpleNamespace(step=limbic_step, xt_prev=None)
    life.pfc_feedback = pfc.clone()
    life.previous_error = 0.0
    life._limbic_fe_ema = None
    life.cfg.limbic_da_valence_gain = 0.5
    bundle = {"atp_mean": 0.5, "lactate": 0.5, "da_phasic": 0.0}

    life._update_limbic(bundle, torch.ones(4), plastic=False,
                        modulate_chemistry=False)
    assert torch.equal(captured["signal"], pfc)


def test_spatial_contract_rejects_stale_lfp_geometry_before_advancing_clocks():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())
    column = core.moe_cortex.columns[0]
    column.lfp.slices["L4"] = slice(0, 1)
    chemistry_tick = core.chemistry.tick
    cortex_tick = core.moe_cortex.global_clock_tick

    with pytest.raises(ValueError, match="LFP geometry"):
        core.life.tick(core, torch.ones(64) * 0.2)

    assert core.chemistry.tick == chemistry_tick
    assert core.moe_cortex.global_clock_tick == cortex_tick


def test_reenabling_with_equivalent_config_preserves_life_state():
    core = tiny_core()
    config = IntegrationConfig()
    core.enable_integrated_organism(config=config)
    original_life = core.life
    original_life.confidence = 0.123
    if original_life.hippo is not None:
        original_life.hippo.total_updates = 17

    core.enable_integrated_organism(config=IntegrationConfig())

    assert core.life is original_life
    assert core.life.confidence == 0.123
    if core.life.hippo is not None:
        assert core.life.hippo.total_updates == 17


def test_changed_integration_config_reports_runtime_reset_scope():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())
    old_life = core.life

    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=3))

    assert core.life is not old_life
    assert core.life.migration["organism_runtime_state_reset"] is True
    assert "episodic_memory" in core.life.migration["reset_state_components"]
    assert core.life.migration["cortical_knowledge_weights_preserved"] is True
    assert "knowledge_weights_preserved" not in core.life.migration


def test_restore_migration_initializes_unaddressed_legacy_pfc_trace():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())
    old_projection = torch.full(
        (core.life.intero.total_dim, core.life.ho.n_in), 0.25)
    core.life.intero.w_pfc_to_insula = old_projection
    del core.life.pfc_feedback

    report = core.apply_restore_migrations()

    assert tuple(core.life.pfc_feedback.shape) == (core.life.ho.n_in,)
    assert torch.count_nonzero(core.life.pfc_feedback) == 0
    assert report["pfc_feedback_state"]["source"] == "no_legacy_zone_addressed_pfc_trace"
    assert core.life.intero.w_pfc_to_insula is None
    assert report["intero_pfc_projection"]["weights_changed"] is True
    assert report["spatial_contract"]["status"] == "valid"

