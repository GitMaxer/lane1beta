"""Boundary and causality contracts for afferent redistribution."""

import pytest
import torch

from ziwago.cortex.afferent_delivery import redistribute_ff


def _masks(shape):
    return tuple(torch.zeros(shape, dtype=torch.bool) for _ in range(4))


def test_observe_mode_is_identity_and_never_mutates_input():
    ff = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    original = ff.clone()
    down, refractory, can_recover, wake = _masks(ff.shape)

    result = redistribute_ff(ff, down=down, refractory=refractory,
                            can_recover=can_recover, wake=wake,
                            layers={"all": slice(0, 3)}, mode="observe")

    assert result is not ff
    assert torch.equal(result, original)
    assert torch.equal(ff, original)


def test_available_moves_only_eligible_donor_mass_within_batch_and_layer():
    ff = torch.tensor([
        [2.0, 2.0, 1.0, 3.0, 4.0, 2.0],
        [5.0, 1.0, 2.0, 1.0, 6.0, 2.0],
    ], dtype=torch.float32)
    down, refractory, can_recover, wake = _masks(ff.shape)
    down[0, :2] = True  # donor mass 4, recipients weighted 1:3 in same layer
    down[1, 0] = True   # row 1 has no eligible recipient in its first layer
    down[1, 4] = True   # this donor cannot cross into the second layer
    can_recover[0, :] = True
    can_recover[1, 0] = True
    can_recover[1, 1:4] = False
    can_recover[1, 4:6] = True
    layers = {"first": slice(0, 4), "second": slice(4, 6)}

    result = redistribute_ff(ff, down=down, refractory=refractory,
                             can_recover=can_recover, wake=wake,
                             layers=layers, mode="available")

    expected = torch.tensor([
        [0.0, 0.0, 2.0, 6.0, 4.0, 2.0],
        [5.0, 1.0, 2.0, 1.0, 0.0, 8.0],
    ])
    torch.testing.assert_close(result, expected)
    for batch in range(ff.shape[0]):
        for layer in layers.values():
            torch.testing.assert_close(result[batch, layer].sum(), ff[batch, layer].sum())
    assert torch.equal(ff, torch.tensor([
        [2.0, 2.0, 1.0, 3.0, 4.0, 2.0],
        [5.0, 1.0, 2.0, 1.0, 6.0, 2.0],
    ]))


def test_down_wake_refractory_and_energy_masks_block_donor_and_receiver_roles():
    ff = torch.tensor([[4.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0]], dtype=torch.float32)
    down, refractory, can_recover, wake = _masks(ff.shape)
    down[0, :4] = True
    wake[0, 1] = True
    refractory[0, 2] = True
    can_recover[0, :3] = True
    can_recover[0, 3] = False
    # 4 receives; 5 is refractory; 6 lacks recovery energy.
    can_recover[0, 4:7] = True
    refractory[0, 5] = True
    can_recover[0, 6] = False

    result = redistribute_ff(ff, down=down, refractory=refractory,
                             can_recover=can_recover, wake=wake,
                             layers={"all": slice(0, 7)}, mode="available")

    assert result[0, 0] == 0.0
    assert result[0, 1] == ff[0, 1]  # wake donor is not moved
    assert result[0, 2] == ff[0, 2]  # refractory donor is not moved
    assert result[0, 3] == ff[0, 3]  # insufficient energy is not moved
    assert result[0, 4] == 5.0
    assert result[0, 5] == ff[0, 5]
    assert result[0, 6] == ff[0, 6]
    torch.testing.assert_close(result.sum(), ff.sum())


def test_no_donor_or_no_nonzero_receiver_leaves_input_unchanged():
    ff = torch.tensor([[0.0, 0.0, 2.0, 3.0]], dtype=torch.float32)
    down, refractory, can_recover, wake = _masks(ff.shape)
    can_recover[0, 2:] = True
    layers = {"all": slice(0, 4)}

    no_donor = redistribute_ff(ff, down=down, refractory=refractory,
                               can_recover=can_recover, wake=wake,
                               layers=layers, mode="available")
    down[0, 2:] = True
    can_recover[0, :2] = True
    no_nonzero_receiver = redistribute_ff(ff, down=down, refractory=refractory,
                                          can_recover=can_recover, wake=wake,
                                          layers=layers, mode="available")

    assert torch.equal(no_donor, ff)
    assert torch.equal(no_nonzero_receiver, ff)


def test_available_does_not_excitate_a_zero_input_receiver():
    ff = torch.tensor([[2.0, 0.0, 3.0]], dtype=torch.float32)
    down, refractory, can_recover, wake = _masks(ff.shape)
    down[0, 0] = True
    can_recover[0, :] = True

    result = redistribute_ff(ff, down=down, refractory=refractory,
                             can_recover=can_recover, wake=wake,
                             layers={"all": slice(0, 3)}, mode="available")

    assert result[0, 0] == 0.0
    assert result[0, 1] == 0.0
    assert result[0, 2] == 5.0
    torch.testing.assert_close(result.sum(), ff.sum())


def test_compete_redistributes_only_donor_cells_by_squared_input():
    ff = torch.tensor([
        [1.0, 3.0, 2.0, 4.0],
        [2.0, 2.0, 5.0, 6.0],
    ], dtype=torch.float32)
    down, refractory, can_recover, wake = _masks(ff.shape)
    down[:, :2] = True
    can_recover[:, :2] = True

    result = redistribute_ff(ff, down=down, refractory=refractory,
                             can_recover=can_recover, wake=wake,
                             layers={"all": slice(0, 4)}, mode="compete")

    expected = torch.tensor([
        [0.4, 3.6, 2.0, 4.0],
        [2.0, 2.0, 5.0, 6.0],
    ])
    torch.testing.assert_close(result, expected)
    for batch in range(ff.shape[0]):
        torch.testing.assert_close(result[batch].sum(), ff[batch].sum())


def test_empty_layer_is_allowed_and_preserves_layerwise_sum():
    ff = torch.tensor([[2.0, 1.0]], dtype=torch.float32)
    down, refractory, can_recover, wake = _masks(ff.shape)
    down[0, 0] = True
    can_recover[:] = True

    result = redistribute_ff(ff, down=down, refractory=refractory,
                             can_recover=can_recover, wake=wake,
                             layers={"empty": slice(0, 0), "full": slice(0, 2)},
                             mode="available")

    torch.testing.assert_close(result.sum(), ff.sum())


@pytest.mark.parametrize("mode", ["invalid", "Available", ""])
def test_unknown_mode_is_rejected(mode):
    ff = torch.ones((1, 2), dtype=torch.float32)
    masks = _masks(ff.shape)

    with pytest.raises(ValueError, match="mode"):
        redistribute_ff(ff, down=masks[0], refractory=masks[1],
                        can_recover=masks[2], wake=masks[3],
                        layers={"all": slice(0, 2)}, mode=mode)


@pytest.mark.parametrize("mask_name,bad_mask", [
    ("down", torch.zeros((1, 2), dtype=torch.uint8)),
    ("refractory", torch.zeros((2, 2), dtype=torch.bool)),
    ("can_recover", torch.zeros(2, dtype=torch.bool)),
    ("wake", torch.zeros((1, 2), dtype=torch.float32)),
])
def test_non_boolean_or_wrong_shape_masks_are_rejected(mask_name, bad_mask):
    ff = torch.ones((1, 2), dtype=torch.float32)
    masks = dict(zip(("down", "refractory", "can_recover", "wake"), _masks(ff.shape)))
    masks[mask_name] = bad_mask

    with pytest.raises(ValueError, match="mask|bool|shape"):
        redistribute_ff(ff, **masks,
                        layers={"all": slice(0, 2)}, mode="observe")


@pytest.mark.parametrize("bad_ff", [
    torch.tensor([[1.0, float("nan")]], dtype=torch.float32),
    torch.tensor([[1.0, -0.1]], dtype=torch.float32),
    torch.tensor([[1, 2]], dtype=torch.int64),
])
def test_non_finite_or_negative_input_is_rejected(bad_ff):
    masks = _masks(bad_ff.shape)

    with pytest.raises(ValueError, match="finite|negative|ff"):
        redistribute_ff(bad_ff, down=masks[0], refractory=masks[1],
                        can_recover=masks[2], wake=masks[3],
                        layers={"all": slice(0, 2)}, mode="observe")


@pytest.mark.parametrize("layers", [
    {"left": slice(0, 1)},  # uncovered column
    {"left": slice(0, 2), "overlap": slice(1, 3)},
    {"bad_step": slice(0, 3, 2)},
    {"out_of_bounds": slice(0, 4)},
])
def test_bad_layer_partitions_are_rejected(layers):
    ff = torch.ones((1, 3), dtype=torch.float32)
    masks = _masks(ff.shape)

    with pytest.raises(ValueError, match="layer|slice|cover|partition"):
        redistribute_ff(ff, down=masks[0], refractory=masks[1],
                        can_recover=masks[2], wake=masks[3],
                        layers=layers, mode="observe")
