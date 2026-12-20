"""Contracts for cohort based FF recovery and afferent gain."""

import torch

from ziwago.cortex.afferent_delivery import redistribute_ff
from ziwago.cortex.column import afferent_gain


def _masks(shape):
    return tuple(torch.zeros(shape, dtype=torch.bool) for _ in range(4))


def test_cohort_moves_proportionally_to_strongest_cells_and_preserves_layer_mass():
    ff = torch.tensor([[2., 3., 1., 4., 1.]])
    down, refractory, can_recover, wake = _masks(ff.shape)
    down[0, :4] = True  # budget 10
    can_recover[0, :4] = True
    out = redistribute_ff(ff, down=down, refractory=refractory,
                          can_recover=can_recover, wake=wake,
                          layers={"a": slice(0, 5)}, mode="cohort", cue_threshold=4.5)
    # floor(10 / 4.5)=2 strongest recipients: 4 and 3
    torch.testing.assert_close(out, torch.tensor([[0., 30/7, 0., 40/7, 1.]]))
    torch.testing.assert_close(out.sum(), ff.sum())


def test_cohort_retains_all_boundary_ties():
    ff = torch.tensor([[4., 2., 2., 2., 1.]])
    down, refractory, can_recover, wake = _masks(ff.shape)
    down.fill_(True)
    can_recover.fill_(True)
    out = redistribute_ff(ff, down=down, refractory=refractory,
                          can_recover=can_recover, wake=wake,
                          layers={"a": slice(0, 5)}, mode="cohort", cue_threshold=5.)
    # Two nominal slots. The three cells tied for second remain symmetric.
    torch.testing.assert_close(out, torch.tensor([[4.4, 2.2, 2.2, 2.2, 0.]]))


def test_cohort_respects_masks_and_never_crosses_row_or_layer():
    ff = torch.tensor([[4., 1., 2., 3., 5., 1.], [4., 1., 2., 3., 5., 1.]])
    down, refractory, can_recover, wake = _masks(ff.shape)
    down[:, :3] = True
    # Row 0 has eligible receiver in layer one; row 1 is blocked by wake.
    can_recover[:, :3] = True
    refractory[0, 2] = True
    wake[1, 0] = True
    out = redistribute_ff(ff, down=down, refractory=refractory,
                          can_recover=can_recover, wake=wake,
                          layers={"a": slice(0, 3), "b": slice(3, 6)},
                          mode="cohort", cue_threshold=4.5)
    torch.testing.assert_close(out[0, :3].sum(), ff[0, :3].sum())
    torch.testing.assert_close(out[0, 3:].sum(), ff[0, 3:].sum())
    torch.testing.assert_close(out[0], torch.tensor([5., 0., 2., 3., 5., 1.]))
    assert torch.equal(out[1], ff[1])


def test_cohort_without_full_cue_budget_is_identity():
    ff = torch.tensor([[1., 2., 0.]])
    down, refractory, can_recover, wake = _masks(ff.shape)
    down.fill_(True)
    can_recover.fill_(True)
    out = redistribute_ff(ff, down=down, refractory=refractory,
                          can_recover=can_recover, wake=wake,
                          layers={"a": slice(0, 3)}, mode="cohort", cue_threshold=4.)
    torch.testing.assert_close(out, ff)


def test_afferent_gain_keeps_snr_term_and_nicotinic_switch():
    ach, snr = 0.8, 2.0
    snr_factor = 1.0 + 0.04 * (snr - 1.25)
    assert afferent_gain(ach, snr, nicotinic=False) == snr_factor
    assert afferent_gain(ach, snr) == (1.0 + 0.35 * ach) * snr_factor
