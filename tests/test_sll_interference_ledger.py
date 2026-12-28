"""Detached numerical controls; native experiment is a separate CLI."""
import numpy as np
import pytest

from tools.probes.sll_interference_ledger import (
    fixed_sgd_interference, margin_attribution,
)


@pytest.mark.parametrize("old_read, sign", [
    ([2., 1.], 1), ([-2., 1.], -1), ([0., 1.], 0),
])
def test_one_step_fixed_read_overlap(old_read, sign):
    w = np.array([[.25, .75, .1], [-.3, .2, .5]])
    z = np.array([1., 0.])
    logits = z @ w
    p = np.exp(logits - logits.max())
    p /= p.sum()
    error = -p.copy()
    error[1] += 1
    gain = .2
    new_w = w + gain * np.outer(z, error)
    result = fixed_sgd_interference(w, new_w, token_ids=(11, 42, 99),
                                   old_target=11, new_target=42,
                                   read_old=np.array(old_read), read_new=z,
                                   probabilities=p, gain=gain)
    assert np.sign(result["old_margin_delta_measured"]) == -sign
    assert result["new_margin_delta_measured"] > 0
    assert abs(result["old_delta_residual"]) < 1e-14
    assert abs(result["new_delta_residual"]) < 1e-14
    ratio = -result["old_margin_delta_measured"] / result["new_margin_delta_measured"]
    assert ratio == pytest.approx(result["geometric_cost_per_new_margin"])


def test_swapped_competitor_and_exact_two_factor_decomposition():
    ids = (13, 7, 42, 99)
    w0 = np.array([[2., 1., 0., -1.], [.1, 0., .3, .2]])
    w1 = np.array([[.7, .1, 0., 1.2], [1., 0., 1., -.3]])
    x0 = np.array([1., .2])
    x1 = np.array([1., .1])
    before = w0.copy()
    after = w1.copy()
    ledger = margin_attribution(w0, w1, token_ids=ids, target=13, eos=42,
                                read_before=x0, read_after=x1,
                                event_before=True, event_after=True)
    assert ledger["before"]["competitor"] == 7
    assert ledger["after"]["competitor"] == 99
    assert ledger["competitor_switched"]
    assert {row["competitor"] for row in ledger["pairs"]} == {7, 42, 99}
    for row in ledger["pairs"]:
        assert row["w_drift"] + row["read_drift"] == pytest.approx(
            row["margin_after"] - row["margin_before"])
        assert abs(row["closure_residual"]) < 1e-14
        assert row["margin_before"] == pytest.approx(
            x0 @ (w0[:, 0] - w0[:, ids.index(row["competitor"])]))
    np.testing.assert_array_equal(w0, before)
    np.testing.assert_array_equal(w1, after)


def test_full_vocabulary_includes_unseen_last_competitor_and_ties():
    ids = tuple(range(50257))
    w = np.zeros((2, len(ids)), dtype=np.float32)
    w[0, 0] = 2.
    w[0, -1] = 2.
    ledger = margin_attribution(w, w, token_ids=ids, target=0, eos=50255,
                                read_before=np.array([1., 0.]),
                                read_after=np.array([1., 0.]),
                                event_before=True, event_after=True, block=257)
    assert ledger["vocabulary_count"] == 50257
    assert ledger["before"]["winner"] == 0
    assert ledger["before"]["competitor"] == 50256
    assert ledger["before"]["margin"] == 0.
    assert ledger["before"]["rank"] == 1
    assert ledger["before"]["worst_rank"] == 2
    assert {r["competitor"] for r in ledger["pairs"]} == {50255, 50256}


@pytest.mark.parametrize("a,b", [(False, True), (True, False), (False, False)])
def test_availability_never_invents_zero_score_or_margin(a, b):
    w = np.eye(2)
    x = np.array([1., 0.])
    ledger = margin_attribution(w, w, token_ids=(0, 1), target=0, eos=1,
                                read_before=x if a else None, read_after=x if b else None,
                                event_before=a, event_after=b)
    assert (ledger["before"] is not None) is a
    assert (ledger["after"] is not None) is b
    assert not ledger["attribution_available"]
    assert ledger["pairs"] == []
    assert ledger["competitor_switched"] is None


def test_reject_bad_inputs_and_nonfinite_final_block():
    w = np.eye(3)
    x = np.ones(3)
    kwargs = dict(token_ids=(0, 1, 2), target=0, eos=1, read_before=x,
                  read_after=x, event_before=True, event_after=True)
    for patch in ({"event_before": False}, {"event_before": 1},
                  {"read_after": np.zeros(3)}, {"token_ids": (0, 1, 1)},
                  {"candidate_ids": (9,)}, {"block": 0}):
        with pytest.raises(ValueError):
            margin_attribution(w, w, **(kwargs | patch))
    bad = w.copy()
    bad[0,-1] = np.nan
    with pytest.raises(ValueError):
        margin_attribution(w, bad, **(kwargs | {"block": 1}))
    with pytest.raises(ValueError):
        fixed_sgd_interference(w, w, token_ids=(0, 1, 2), old_target=0,
                               new_target=1, read_old=x, read_new=x,
                               probabilities=np.array([.5, .5, .5]), gain=.1)


def test_eos_target_never_compares_itself_and_allows_distinct_content():
    w = np.eye(3)
    x = np.ones(3)
    row = margin_attribution(w, w, token_ids=(0, 1, 2), target=2, eos=2,
                             read_before=x, read_after=x, event_before=True,
                             event_after=True, candidate_ids=(1, 2))
    assert {p["competitor"] for p in row["pairs"]} == {0, 1}


def test_native_rank_one_writer_measured_rounding():
    torch = pytest.importorskip("torch")
    from ziwago.cortex.spiking_language import _update_projector
    g = torch.Generator().manual_seed(71)
    w0 = torch.randn(17, 91, generator=g)
    x = torch.randn(17, generator=g)
    z = x + .01 * torch.randn(17, generator=g)
    p = torch.softmax(z @ w0, 0)
    error = -p.clone()
    error[8] += 1.
    w1 = w0.clone()
    with torch.no_grad():
        _update_projector(w1, z, error, .2, optimizer="sgd", weight_decay=0)
    row = fixed_sgd_interference(w0.numpy(), w1.numpy(),
                                 token_ids=tuple(range(91)), old_target=7,
                                 new_target=8, read_old=x.numpy(), read_new=z.numpy(),
                                 probabilities=p.numpy(), gain=.2)
    assert row["old_margin_delta_measured"] < 0
    assert row["new_margin_delta_measured"] > 0
    assert abs(row["old_delta_residual"]) < 2e-6
    assert abs(row["new_delta_residual"]) < 2e-6
