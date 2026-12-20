import pytest
import torch

from ziwago.config import MotorCfg
from ziwago.motor.pool import MotorPool


def make_pool(*, vocab=6, n_l5=3, n_hipp=2, n_lap=2, n_gw=2, n_wm=2):
    return MotorPool(
        vocab, n_l5, n_hipp, n_lap,
        MotorCfg(sub_ticks=1, sigma_ou=0.0),
        n_gw=n_gw, n_wm=n_wm, allow_experimental=True,
    )


def test_pool_declares_cpu_only_contract_and_accepts_single_l5_vector():
    pool = make_pool()
    with pytest.raises(ValueError, match="CPU-only"):
        pool.reset_state(1, device="cuda")

    pool.reset_state(1)
    aligned = pool._align_l5(torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64))
    assert aligned.shape == (1, 3)
    assert aligned.dtype == torch.float32

    with pytest.raises(ValueError, match="batch dimension"):
        pool._align_l5(torch.zeros(2, 3))


def test_reset_state_clears_episode_traces_and_context_cache():
    pool = make_pool()
    pool.reset_state(1)
    pool.prev_winner.fill_(1)
    pool.prev2_winner.fill_(1)
    pool._last_counts.fill_(1)
    pool.eligibility.fill_(1)
    pool.z_pre.fill_(1)
    pool.rate_win.fill_(1)
    pool.rate_post.fill_(1)
    pool.rate_aff.fill_(1)
    pool._last_lap = torch.ones(2)
    pool._last_concept = torch.ones(4)
    pool._bg_decision = torch.ones(2)
    pool._explore_drive = 0.8

    pool.reset_state(2)

    for tensor in (
        pool.prev_winner, pool.prev2_winner, pool._last_counts,
        pool.eligibility, pool.z_pre, pool.rate_win, pool.rate_post,
        pool.rate_aff, pool.counts,
    ):
        assert torch.count_nonzero(tensor) == 0
    assert pool.v.shape == (2, pool.vocab)
    assert pool._last_lap is None
    assert pool._last_concept is None
    assert pool._bg_decision is None
    assert pool._explore_drive == 0.0


def test_categorical_motor_errors_are_zero_sum_with_and_without_spikes():
    pool = make_pool()
    soft = torch.softmax(torch.arange(pool.vocab, dtype=torch.float32), dim=0)

    for rate in (torch.tensor([0.5, 0, 0, 0, 0, 0.]), torch.zeros(pool.vocab)):
        err, err_lat = pool._prediction_errors(3, rate, soft)
        assert float(err.sum()) == pytest.approx(0.0, abs=1e-6)
        assert float(err_lat.sum()) == pytest.approx(0.0, abs=1e-6)
        assert err[3] > 0


def test_unknown_target_does_not_train_apical_context_projections():
    pool = make_pool()
    pool.reset_state(1)
    pool._last_lap = torch.ones(pool.n_lap)
    pool._last_hipp = torch.ones(pool.n_hipp)
    pool._last_gw = torch.ones(pool.n_gw)
    pool._last_wm = torch.ones(pool.n_wm)
    pool._last_concept = torch.ones(4)
    pool.w_concept_m = torch.zeros(pool.vocab, 4)
    before = [
        pool.w_lap.clone(), pool.w_lap_slow.clone(),
        pool.w_hip.clone(), pool.w_hip_slow.clone(),
        pool.w_gw.clone(), pool.w_wm.clone(), pool.w_concept_m.clone(),
    ]

    pool.learn(1, torch.ones(pool.n_l5), f_mod=1.0)

    after = [
        pool.w_lap, pool.w_lap_slow, pool.w_hip, pool.w_hip_slow,
        pool.w_gw, pool.w_wm, pool.w_concept_m,
    ]
    for old, new in zip(before, after):
        torch.testing.assert_close(new, old)


def test_consolidation_protects_mature_lat2_and_role_spines_and_clears_traces():
    pool = make_pool()
    pool.reset_state(1)
    pool.w_lat2_slow[2, 3] = 1.0
    pool.w_lat2[2, 3] = 0.0
    pool.lat2_spine_health[2, 3] = 1.0
    pool.w_role_slow[2, 1] = 1.0
    pool.w_role[2, 1] = 0.0
    pool.role_spine_health[2, 1] = 1.0
    pool.prev_winner.fill_(1)
    pool.eligibility.fill_(1)
    pool.z_pre.fill_(1)

    pool.consolidate(factor=1.0)

    assert pool.w_lat2_slow[2, 3] > 0.8
    assert pool.w_role_slow[2, 1] > 0.8
    assert torch.count_nonzero(pool.prev_winner) == 0
    assert torch.count_nonzero(pool.eligibility) == 0
    assert torch.count_nonzero(pool.z_pre) == 0


def test_reset_statistics_reinitializes_only_target_frequency_ema():
    pool = make_pool()
    pool.target_freq_ema.fill_(0.5)
    weights = pool.w_l5.clone()

    pool.reset_statistics()

    torch.testing.assert_close(
        pool.target_freq_ema,
        torch.full_like(pool.target_freq_ema, 1.0 / pool.vocab),
    )
    torch.testing.assert_close(pool.w_l5, weights)


@pytest.mark.parametrize("factor", [-0.1, 1.1, float("nan")])
def test_consolidation_rejects_invalid_factor(factor):
    pool = make_pool()
    with pytest.raises(ValueError, match="factor"):
        pool.consolidate(factor)
