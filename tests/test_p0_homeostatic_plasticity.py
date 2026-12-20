from __future__ import annotations

import pytest
import torch

from ziwago.config import (
    DEFAULT_TARGET_SPIKE_RATE,
    HomeostasisCfg,
    USNeuronCfg,
    USSynapseCfg,
    ZoneCfg,
)
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.column import CorticalColumn
from ziwago.homeostasis.controller import HomeostaticController


def _tiny_column(name="SENS"):
    column = CorticalColumn(
        zcfg=ZoneCfg(name=name, g=0.5, n_neurons=8, n_pv=2, n_sst=2, n_vip=2),
        n_in=4,
        n_fb=8,
        ncfg=USNeuronCfg(stochastic=False),
        scfg=USSynapseCfg(density=1.0),
        seed=19,
    )
    column.reset_state(1)
    return column


def test_intrinsic_target_is_shared_and_inside_the_requested_band():
    assert DEFAULT_TARGET_SPIKE_RATE == pytest.approx(0.03)
    assert USNeuronCfg().target_spike_rate == pytest.approx(DEFAULT_TARGET_SPIKE_RATE)
    assert HomeostasisCfg().target_spike_rate == pytest.approx(DEFAULT_TARGET_SPIKE_RATE)
    assert USSynapseCfg().decay == pytest.approx(0.999998)


@pytest.mark.parametrize(("sign", "polarity"), [("exc", 1.0), ("inh", -1.0)])
def test_synapse_initialization_learning_and_capture_keep_declared_polarity(sign, polarity):
    synapse = GenesisSynapse(
        n_pre=6, n_post=4,
        cfg=USSynapseCfg(density=1.0, sign=sign),
        name=f"p0-polarity-{sign}", seed=23, init_scale=0.4)
    if polarity > 0:
        assert torch.all(synapse.w_slow[synapse.mask] >= 0.0)
    else:
        assert torch.all(synapse.w_slow[synapse.mask] <= 0.0)

    synapse.learn(
        error=torch.tensor([[-1.0, 1.0, -0.5, 2.0]]),
        s_pre=torch.ones(1, 6), s_post=torch.ones(1, 4), f_mod=1.0)
    synapse.w_fast.fill_(polarity * 0.3)
    synapse.tag.fill_(1.0)
    synapse.consolidate_tagged(torch.ones(6), factor=0.5)
    assert torch.all(synapse.w_slow[synapse.mask] * polarity >= 0.0)
    assert torch.all(synapse.w_fast[synapse.mask] * polarity >= 0.0)


def test_synaptic_row_scaling_is_bounded_masked_and_preserves_fast_weights():
    synapse = GenesisSynapse(
        n_pre=8, n_post=5,
        cfg=USSynapseCfg(density=1.0, sign="inh", w_min=-2.0, w_max=0.0),
        name="p0-scale-test", seed=4, init_scale=0.4)
    # Build a physically valid inhibitory test state (the production
    # initializer's sign handling is audited by the E/I stream separately).
    synapse.w_slow.abs_().neg_()
    synapse.target_row_norm = synapse.w_slow.norm(dim=1, keepdim=True).clone()
    target = synapse.target_row_norm.clone()
    synapse.w_fast.fill_(-0.2)
    fast_before = synapse.w_fast.clone()
    with torch.no_grad():
        synapse.w_slow[0].mul_(0.1)
        synapse.w_slow[1].mul_(3.0)
        synapse.w_slow[2].zero_()
        synapse.mask[3].fill_(False)
        synapse.w_slow[3].zero_()
    before = synapse.w_slow.norm(dim=1)

    stats = synapse.homeostatic_scale(sigma_factor=1.005)

    after = synapse.w_slow.norm(dim=1)
    valid = torch.tensor([True, True, False, False, True])
    ratios = after[valid] / before[valid]
    assert stats["status"] == "applied"
    assert stats["rows_eligible"] == 3
    assert stats["rows_zero_norm"] == 1
    assert stats["rows_without_edges"] == 1
    assert torch.all((ratios >= 0.98) & (ratios <= 1.02))
    assert float(stats["relative_error_after"]) < float(stats["relative_error_before"])
    assert torch.all(synapse.w_slow <= 0.0), "positive row scaling must preserve inhibitory sign"
    assert torch.count_nonzero(synapse.w_slow[~synapse.mask]) == 0
    torch.testing.assert_close(synapse.w_fast, fast_before)
    torch.testing.assert_close(synapse.target_row_norm, target)


def test_homeostatic_scale_cannot_update_durable_weights_when_learning_is_disabled():
    synapse = GenesisSynapse(
        n_pre=8, n_post=5,
        cfg=USSynapseCfg(density=1.0, sign="exc"),
        name="p0-eval-scale-guard", seed=29, init_scale=0.4)
    synapse.target_row_norm = synapse.w_slow.norm(dim=1, keepdim=True).clone()
    with torch.no_grad():
        synapse.w_slow[0].mul_(0.1)
    before_slow = synapse.w_slow.clone()
    before_fast = synapse.w_fast.clone()
    synapse.learning_enabled = False

    report = synapse.homeostatic_scale(sigma_factor=1.2)

    assert report["status"] == "blocked_learning_disabled"
    torch.testing.assert_close(synapse.w_slow, before_slow)
    torch.testing.assert_close(synapse.w_fast, before_fast)


def test_slow_scaling_reports_weight_explosion_and_collapsed_active_rows():
    synapse = GenesisSynapse(
        n_pre=8, n_post=5,
        cfg=USSynapseCfg(density=1.0, sign="exc"),
        name="p0-weight-pathology", seed=5, init_scale=0.4)
    with torch.no_grad():
        synapse.w_slow[0].zero_()
        synapse.w_slow[1, 0] = 1_500.0

    stats = synapse.homeostatic_scale(weight_explode=1_000.0,
                                      weight_collapse=1e-6)

    assert stats["weight_explosion"] is True
    assert stats["max_abs_weight_before"] == pytest.approx(1_500.0)
    assert stats["rows_below_collapse_threshold"] == 1
    assert stats["weight_explode_threshold"] == 1_000.0

    with torch.no_grad():
        synapse.w_fast[2, 0] = 1_250.0
    stats_fast = synapse.homeostatic_scale(weight_explode=1_000.0,
                                           weight_collapse=1e-6)
    assert stats_fast["weight_explosion"] is True
    assert stats_fast["max_abs_w_fast_before"] == pytest.approx(1_250.0)


def test_controller_reports_scaling_and_leaves_threshold_to_local_ip():
    column = _tiny_column()
    # One controller cycle here is one millisecond; align the configured
    # physical interval with the test's first 1 ms regulate() call.
    controller = HomeostaticController(HomeostasisCfg(
        wnorm_every=1, regulation_reference_dt_ms=1.0))
    pool = column.pyr
    theta_before = pool.theta.clone()
    with torch.no_grad():
        column.w_ff.w_slow[0].mul_(0.2)

    report = controller.regulate([column], sigma=controller.cfg.target_sigma)

    ip = report["intrinsic_plasticity"]
    assert ip["target_spike_rate"] == pytest.approx(0.03)
    assert ip["columns_measured"] == 1
    assert ip["target_mismatch_columns"] == 0
    assert ip["by_column"][column.name]["owner"] == "USNeuronPool.step"
    assert ip["by_column"][column.name]["controller_wrote_theta"] is False
    torch.testing.assert_close(pool.theta, theta_before)

    scale = report["synaptic_scaling"]
    assert scale["status"] == "applied"
    assert scale["due"] is True
    assert scale["synapses_updated"] == 3
    assert scale["rows_scaled"] > 0
    assert scale["relative_error_after"] < scale["relative_error_before"]
    assert scale["by_column"][column.name]["ff"]["applied_factor_min"] >= 0.98
    assert scale["by_column"][column.name]["ff"]["applied_factor_max"] <= 1.02


def test_controller_only_scales_when_slow_interval_is_due():
    column = _tiny_column()
    controller = HomeostaticController(HomeostasisCfg(wnorm_every=2))
    before = column.w_ff.w_slow.clone()

    report = controller.regulate([column], sigma=controller.cfg.target_sigma)

    assert report["synaptic_scaling"]["status"] == "not_due"
    assert report["synaptic_scaling"]["due"] is False
    torch.testing.assert_close(column.w_ff.w_slow, before)


def test_controller_applies_pathology_thresholds_on_the_scaling_cadence():
    column = _tiny_column()
    column.pathology_cfg.w_explode = 0.1
    controller = HomeostaticController(HomeostasisCfg(
        wnorm_every=1, regulation_reference_dt_ms=1.0))
    with torch.no_grad():
        row, col_idx = torch.nonzero(column.w_ff.mask, as_tuple=False)[0].tolist()
        column.w_ff.w_slow[row, col_idx] = 0.5

    report = controller.regulate([column], sigma=controller.cfg.target_sigma)

    pathology = report["synaptic_weight_pathology"]
    assert pathology["status"] == "measured"
    assert pathology["events"] >= 1
    assert pathology["by_column"][column.name]["ff"]["weight_explosion"] is True
