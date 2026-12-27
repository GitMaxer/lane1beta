"""Isolated CAM CA3 diagnostics; no checkpoint or new runtime imports."""
from __future__ import annotations

import numpy as np
import pytest

from tools.probes.cam_research.cam_retrieval import (
    ca3_trajectory, native_ca3_trajectory, fit_read_window, read_at_window,
    symmetry_diagnostic, sequence_variant, gated_retrieval, fit_association,
    capacity_frontier,
)


def test_ca3_reference_equations_and_no_mutation():
    rng = np.random.default_rng(42)
    q = rng.normal(size=(2, 4))
    auto, assoc, seq = rng.normal(size=(3, 4, 4))*.2
    before = [x.copy() for x in (q, auto, assoc, seq)]
    states = ca3_trajectory(q, auto, assoc, seq, 5, cue_gain=-.2)
    assert states.shape == (6, 2, 4)
    np.testing.assert_array_equal(states[0], q)
    for t in range(5):
        expected = np.tanh(2*states[t]@auto.T + .35*states[t]@seq.T
                           + 2*q@assoc.T - .2*q)
        np.testing.assert_allclose(states[t+1], expected, atol=1e-15, rtol=1e-14)
    for x, y in zip((q, auto, assoc, seq), before):
        np.testing.assert_array_equal(x, y)
    states[0].fill(0)
    np.testing.assert_array_equal(q, before[0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1j, True])
def test_ca3_reference_rejects_bad_population(bad):
    w = np.eye(1)
    with pytest.raises(ValueError):
        ca3_trajectory(np.array([bad]), w, w, w, 2)


def test_read_window_dev_selection_frozen_ties_and_no_target_at_read():
    # Both cases are right at t=1, and wrong at later steps.
    y = np.array([[1, 0], [0, 1]])
    tr = np.array([[[1., 1.], [1., -1.], [-1., 1.]],
                   [[1., 1.], [-1., 1.], [1., -1.]]])
    policy = fit_read_window(tr, y, objective="exact_match")
    assert policy.step == 1 and policy.dev_scores == (1., 0.)
    # No target is accepted by read_at_window; it returns same fixed index
    # even when deployment trajectory has the opposite label distribution.
    holdout = np.array([[1., 1.], [-1., -1.], [1., 1.]])
    np.testing.assert_array_equal(read_at_window(holdout, policy), holdout[1])
    copy = read_at_window(holdout, policy)
    copy[0] = 50
    assert holdout[1, 0] == -1
    with pytest.raises(ValueError):
        read_at_window(holdout[:1], policy)
    tie_policy = fit_read_window(np.repeat(tr[:, :1], 3, axis=1), y,
                                 candidate_steps=[2, 0, 1])
    assert tie_policy.step == 0
    with pytest.raises(ValueError):
        fit_read_window(tr, y+1)
    bipolar_policy = fit_read_window(tr, 2*y-1, target_encoding="bipolar")
    assert bipolar_policy.step == 1


def test_sequence_decomposition_energy_and_skew_direction():
    w = np.array([[1., 2.], [0., -3.]])
    out = symmetry_diagnostic(w)
    s, a = out["symmetric"], out["skew"]
    np.testing.assert_array_equal(s, s.T)
    np.testing.assert_array_equal(a, -a.T)
    np.testing.assert_allclose(s+a, w)
    assert out["informative"] is True
    assert out["symmetric_share"] + out["skew_share"] == pytest.approx(1.)
    x = np.array([5., -4.])
    assert x@a@x == 0.
    np.testing.assert_array_equal(sequence_variant(w, 0.), s)
    np.testing.assert_array_equal(sequence_variant(w, -1.), w.T)
    zero = symmetry_diagnostic(np.zeros((2, 2)))
    assert not zero["informative"] and zero["skew_share"] is None
    with pytest.raises(ValueError):
        symmetry_diagnostic(np.zeros((2, 3)))


def test_gated_trajectory_simultaneous_euler_controls_and_no_mutation():
    x = np.array([.6, -.2])
    z = np.array([1., -1.])
    j = np.array([[.2, .5], [.1, -.4]])
    w = np.array([[.4, -.1], [-.3, .7]])
    p = np.tanh(x)
    before = [i.copy() for i in (x, z, j, w)]
    finite = gated_retrieval(x, j, w, z, steps=1, dt=.2, gamma=3.)
    gate = 1/(1+np.exp(-3*z))
    np.testing.assert_allclose(finite.gates[0], gate)
    np.testing.assert_allclose(finite.states[1], x+.2*gate*(-x+j@p))
    np.testing.assert_allclose(finite.modulator_states[1], z+.2*(-z+w@p))
    hard = gated_retrieval(x, j, w, z, steps=1, mode="hard")
    assert hard.states[1, 1] == x[1]
    static = gated_retrieval(x, j, w, z, steps=3, mode="static_hard")
    np.testing.assert_array_equal(static.gates, np.tile([1., 0.], (3, 1)))
    np.testing.assert_array_equal(static.states[:, 1], np.repeat(x[1], 4))
    cue = gated_retrieval(x, j, w, z, steps=3, mode="cue_only")
    np.testing.assert_array_equal(cue.states, np.tile(x, (4, 1)))
    c = gated_retrieval(x, j, w, z, mode="constant")
    g0 = gated_retrieval(x, j, w, z, gamma=0.)
    np.testing.assert_array_equal(c.states, g0.states)
    assert np.all(c.gates == .5)
    for before_x, actual in zip(before, (x, z, j, w)):
        np.testing.assert_array_equal(before_x, actual)
    with pytest.raises(ValueError):
        gated_retrieval(x, j, w, z, dt=.5, tau_z=.2)
    with pytest.raises(ValueError):
        gated_retrieval(x, j, w, z, mode="unknown")


def test_hebbs_accumulation_and_delta_residual_write():
    k = np.array([[1., 1.], [1., 1.]])
    v = np.array([[1., -1.], [-1., 1.]])
    hebb = fit_association(k, v, method="hebb")
    np.testing.assert_array_equal(hebb, np.zeros((2, 2)))
    delta = fit_association(k, v, method="delta")
    np.testing.assert_allclose(delta@k[-1], v[-1], atol=2e-12)
    with pytest.raises(ValueError):
        fit_association([[0., 0.]], [[1., -1.]])


def test_capacity_frontier_reproducibility_and_comparable_resources():
    params = dict(width=16, loads=(4, 8), seeds=(17, 29), noise=.25, overlap=.3)
    results = capacity_frontier(**params)
    assert results == capacity_frontier(**params)
    assert len(results) == 8
    for a, b in zip(results[::2], results[1::2]):
        assert a["method"] == "hebb" and b["method"] == "delta"
        for f in ("seed", "load", "weight_bytes", "known_count", "unknown_count",
                  "mean_abs_key_overlap", "noise_fraction"):
            assert a[f] == b[f]
        for result in (a, b):
            assert 0 <= result["exact_match"] <= result["bit_accuracy"] <= 1
            assert result["weight_bytes"] == 16*16*8
            assert result["corrected_corrupted_bits"] is None
    auto = capacity_frontier(width=8, loads=(2,), seeds=(17,), noise=.25,
                             association="auto")
    assert all(0 <= r["corrected_corrupted_bits"] <= 1 for r in auto)
    assert all(0 <= r["damaged_clean_bits"] <= 1 for r in auto)
    with pytest.raises(ValueError):
        capacity_frontier(seeds=(17, 17))
    with pytest.raises(ValueError):
        capacity_frontier(noise=1.1)


@pytest.mark.parametrize("ach,ado,tick,cue_gain", [(1., 0., 0, .1), (.2, .6, 13, -.15), (.8, .2, 29, 0.)])
def test_native_ca3_final_matches_owner_while_probe_is_read_only(ach, ado, tick, cue_gain):
    torch = pytest.importorskip("torch")
    from ziwago.config import HippocampusCfg
    from ziwago.memory.hippocampus import Hippocampus

    h = Hippocampus(HippocampusCfg(n_ec=8, n_dg=16, n_ca3=12), seed=11)
    rng = torch.Generator().manual_seed(7)
    for _ in range(3):
        a = torch.randn(12, generator=rng)
        b = torch.randn(12, generator=rng)
        h.ca3_store_pair(a, b)
    h._ach, h.adenosine, h.tick_n = ach, ado, tick
    q = torch.randn(2, 12, generator=rng)
    h.last_ca3_metrics = {"sentinel": 7.}
    rng_before = h._rng.get_state().clone()
    global_rng = torch.random.get_rng_state().clone()
    weights_before = [getattr(h, k).clone() for k in ("w_ca3", "w_ca3_assoc", "w_ca3_seq")]
    q_before = q.clone()
    prev = h._prev_ca3_act.clone()
    states = native_ca3_trajectory(h, q, cue_gain)
    assert h.last_ca3_metrics == {"sentinel": 7.}
    assert h.tick_n == tick and h._ach == ach and h.adenosine == ado
    assert torch.equal(h._rng.get_state(), rng_before)
    assert torch.equal(torch.random.get_rng_state(), global_rng)
    assert torch.equal(h._prev_ca3_act, prev) and h.n_stored == 3
    assert torch.equal(q, q_before)
    for k, old in zip(("w_ca3", "w_ca3_assoc", "w_ca3_seq"), weights_before):
        assert torch.equal(getattr(h, k), old)
    expected = h.ca3_retrieve(q, cue_gain)
    assert torch.equal((states[-1] > 0).float(), expected)
    assert states.shape == (h.last_ca3_metrics["n_steps"]+1, 2, 12)
    # Reference float64 cross-check; native exact output compared above.
    np_states = ca3_trajectory(q.numpy(), *[w.numpy() for w in weights_before],
                               states.shape[0]-1, cue_gain=cue_gain)
    np.testing.assert_allclose(states.numpy(), np_states, atol=5e-6)
    states[0].zero_()
    assert torch.equal(q, q_before)


def test_native_ca3_rejects_nonfinite_state_without_publishing_metrics():
    torch = pytest.importorskip("torch")
    from ziwago.config import HippocampusCfg
    from ziwago.memory.hippocampus import Hippocampus
    h = Hippocampus(HippocampusCfg(n_ec=8, n_dg=16, n_ca3=12), seed=5)
    h.w_ca3[0, 0] = float("nan")
    h.last_ca3_metrics = {"sentinel": 7.}
    with pytest.raises(ValueError):
        native_ca3_trajectory(h, torch.ones(12))
    assert h.last_ca3_metrics == {"sentinel": 7.}


def test_native_ca3_cpu_autocast_exact_final_and_detached_window():
    torch = pytest.importorskip("torch")
    from ziwago.config import HippocampusCfg
    from ziwago.memory.hippocampus import Hippocampus
    h = Hippocampus(HippocampusCfg(n_ec=8, n_dg=16, n_ca3=12), seed=1)
    g = torch.Generator().manual_seed(7)
    for _ in range(3):
        h.ca3_store_pair(torch.randn(12, generator=g), torch.randn(12, generator=g))
    q = torch.randn(12, generator=g, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        states = native_ca3_trajectory(h, q)
        assert not states.requires_grad
        with torch.no_grad():
            expected = h.ca3_retrieve(q)
    assert torch.equal((states[-1] > 0).float(), expected)
    policy = fit_read_window(states.numpy()[None], expected.detach().numpy()[None])
    read = read_at_window(states, policy)
    assert torch.equal(read, states[policy.step])
    assert read.device == q.device and read.dtype == states.dtype
    assert not read.requires_grad
    read.zero_()
    assert not torch.equal(read, states[policy.step])
