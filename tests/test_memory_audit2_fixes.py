from __future__ import annotations

import math
import warnings

import pytest
import torch

from ziwago.memory.dual_hippocampus import MergedLaplaceBank
from ziwago.memory.laplace import LaplaceBank
from ziwago.memory.nsm import NarrativeSelfModule
from ziwago.memory.phase_vsa import ThetaGammaStoryBinder
from ziwago.memory.tcc import ToroidalRelationAttractor
from ziwago.memory.working import SilentWorkingMemory


def _ctx(d: int = 8, seed: int = 0) -> torch.Tensor:
    return torch.where(
        torch.randn(d, generator=torch.Generator().manual_seed(seed)) >= 0.0,
        1.0,
        -1.0,
    )


def test_nsm_keeps_opposite_valence_retrievable_under_extreme_mood():
    nsm = NarrativeSelfModule(d_vec=8, max_episodes=4, tau_m=3600.0)
    context = _ctx(seed=1)
    nsm.record_episode(context, 0.0, -1.0, 1.0)
    nsm.record_episode(context, 100.0, 1.0, 1.0)
    # This extreme mood previously multiplied the opposite-valence score by zero.
    nsm.mood = lambda _t: 1.0
    idx, scores = nsm.retrieve(context, 100.0, top_k=2)
    score_by_id = {int(i): float(s) for i, s in zip(idx, scores)}
    assert score_by_id[0] > 0.0
    assert score_by_id[0] < score_by_id[1]


def test_nsm_validates_nonfinite_episode_before_mutating_ring_buffer():
    nsm = NarrativeSelfModule(d_vec=8, max_episodes=4)
    with pytest.raises(ValueError, match="finite"):
        nsm.record_episode(torch.full((8,), float("nan")), 0.0, 0.0, 0.5)
    with pytest.raises(ValueError, match="finite"):
        nsm.record_episode(_ctx(), float("inf"), 0.0, 0.5)
    assert nsm.count == 0 and nsm.ptr == 0


def test_nsm_uses_fp64_absolute_timestamps_and_migrates_older_fp32_state():
    nsm = NarrativeSelfModule(d_vec=8, max_episodes=4, tau_m=1.0)
    large_time = float(2**25)
    context = _ctx(seed=3)
    nsm.record_episode(context, large_time, 1.0, 1.0)
    nsm.record_episode(context, large_time + 1.0, -1.0, 1.0)
    assert nsm.t.dtype == torch.float64
    assert nsm.mood(large_time + 1.0) < -0.4

    state = nsm.export_state_dict()
    state["t"] = state["t"].float()  # old snapshots used fp32 timestamps
    restored = NarrativeSelfModule(d_vec=8, max_episodes=4)
    restored.load_state_dict(state)
    assert restored.t.dtype == torch.float64


def test_nsm_rejects_malformed_checkpoint_tensor_shapes_and_missing_fields():
    nsm = NarrativeSelfModule(d_vec=8, max_episodes=4)
    state = nsm.export_state_dict()
    bad_shape = dict(state)
    bad_shape["w_self"] = torch.zeros(8, 7)
    with pytest.raises(ValueError, match="shape"):
        nsm.load_state_dict(bad_shape)
    missing = dict(state)
    del missing["H"]
    with pytest.raises(ValueError, match="missing"):
        nsm.load_state_dict(missing)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_nsm_accepts_cuda_episode_and_query_on_cpu_owned_buffers():
    nsm = NarrativeSelfModule(d_vec=8, max_episodes=4)
    context = _ctx().cuda()
    nsm.record_episode(context, 0.0, 0.5, 0.5)
    idx, scores = nsm.retrieve(context, 0.0, top_k=1)
    assert int(idx[0]) == 0 and float(scores[0]) > 0.0
    assert nsm.H.device.type == "cpu"


def test_working_memory_does_not_recurrent_hold_from_subthreshold_facilitation():
    wm = SilentWorkingMemory(n=2)
    wm.facil.fill_(1e-4)  # maximum column sum = 2e-4, below the hold floor
    wm.bump.fill_(1.0)
    wm.tick(dt=1.0, active_hold=True)
    assert torch.allclose(wm.bump, torch.full((2,), math.exp(-1.0 / 20.0)))


def test_working_memory_exponential_decay_stays_nonnegative_for_large_dt():
    wm = SilentWorkingMemory(n=2, tau_facil=3000.0)
    wm.facil.fill_(0.5)
    wm.bump.fill_(0.5)
    wm.tick(dt=4000.0)
    expected = 0.5 * math.exp(-4000.0 / 3000.0)
    assert torch.all(wm.facil > 0.0)
    assert torch.allclose(wm.facil, torch.full_like(wm.facil, expected))
    assert torch.all(wm.bump >= 0.0)
    with pytest.raises(ValueError, match="dt"):
        wm.tick(dt=float("nan"))


def test_phase_boundary_discards_numerical_noise_below_frame_floor():
    binder = ThetaGammaStoryBinder(dim=8, n_slots=7, seed=1)
    binder.story_frame.fill_(complex(1e-7, -1e-7))
    binder.clause_frame.zero_()
    binder.notify_boundary()
    assert torch.count_nonzero(binder.story_frame) == 0


def test_gamma_index_is_the_subcycle_index_within_theta():
    binder = ThetaGammaStoryBinder(dim=8, n_slots=7, theta_hz=8.0, gamma_hz=40.0)
    x = torch.zeros(1, 8)
    indices = [binder.step(x, dt=25.0, learn=False).gamma_index for _ in range(5)]
    assert indices == [1, 2, 3, 4, 0]


def test_phase_binder_promotes_low_precision_inputs_to_stable_fp32():
    binder = ThetaGammaStoryBinder(dim=8, n_slots=7)
    out = binder.step(torch.ones(1, 8, dtype=torch.float16), learn=False)
    assert out.role_vec.dtype == torch.float32
    assert torch.isfinite(out.context_vec).all()
    assert binder.w_lex_role.dtype == torch.float32


def test_laplace_bank_validates_time_constants_and_uses_explicit_dt():
    with pytest.raises(ValueError, match="tau_min"):
        LaplaceBank(feature_dim=4, tau_min=8.0, tau_max=4.0)
    with pytest.raises(ValueError, match="dt"):
        LaplaceBank(feature_dim=4, dt=0.0)
    bank = LaplaceBank(feature_dim=1, num_scales=2, tau_min=1.0, tau_max=9.0, dt=2.0)
    bank.step(torch.ones(1, 1))
    state = bank.step(torch.zeros(1, 1))
    assert float(state[0, 0, 0]) == pytest.approx(math.exp(-2.0), rel=1e-6)


def test_laplace_time_cells_use_linear_scale_boundaries():
    bank = LaplaceBank(feature_dim=1, num_scales=4)
    bank.reset_state(batch=1)
    bank.state.zero_()
    bank.state[0, 0, 0] = 10.0
    cells = bank.time_cells()
    assert float(cells[0, 0, 0]) == pytest.approx(5.0)
    assert float(cells[-1, 0, 0]) == 0.0


def test_merged_laplace_validates_spectrum_and_moves_alpha_with_state():
    with pytest.raises(ValueError, match="tau_min"):
        MergedLaplaceBank(feature_dim=4, tau_min=10.0, tau_max=4.0)
    bank = MergedLaplaceBank(feature_dim=2, num_scales=4, dt=2.0)
    state = bank.step(torch.ones(1, 2, dtype=torch.float64))
    assert state.dtype == torch.float64
    assert bank.alphas.dtype == torch.float64
    assert bank.time_cells().shape == state.shape


def test_tcc_compatibility_alias_dispatches_to_override():
    class CustomTCC(ToroidalRelationAttractor):
        def recurrent_drive(self):
            return torch.full_like(self.activity, 3.0)

    tcc = CustomTCC(grid_size=4, d_vec=2)
    assert torch.all(tcc._recurrent_drive() == 3.0)


def test_tcc_relation_replacement_is_explicit_and_warns_on_changed_vector():
    tcc = ToroidalRelationAttractor(grid_size=4, d_vec=4)
    first = torch.tensor([1.0, 0.0, 0.0, 0.0])
    second = torch.tensor([0.0, 1.0, 0.0, 0.0])
    tcc.store_relation("agent", first)
    with pytest.raises(KeyError, match="already stored"):
        tcc.store_relation("agent", second, overwrite=False)
    with pytest.warns(RuntimeWarning, match="being replaced"):
        tcc.store_relation("agent", second)
    assert torch.equal(tcc.anchor_vecs["agent"], second)


def test_tcc_load_rejects_missing_or_malformed_state_fields():
    tcc = ToroidalRelationAttractor(grid_size=4, d_vec=4)
    tcc.store_relation("agent", torch.ones(4))
    state = tcc.export_state_dict()
    missing = dict(state)
    del missing["anchors"]
    with pytest.raises(ValueError, match="missing"):
        ToroidalRelationAttractor().load_state_dict(missing)
    malformed = dict(state)
    malformed["anchor_vecs"] = {"agent": torch.zeros(3)}
    with pytest.raises(ValueError, match="invalid shape"):
        ToroidalRelationAttractor().load_state_dict(malformed)

