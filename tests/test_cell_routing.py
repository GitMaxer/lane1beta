import pytest
import torch

from ziwago.cognition.language.cell_binding import source_mass


def routing_inputs():
    # Each row of targets describes the destinations of one spiking neuron.
    spikes = torch.tensor([[2., 1., 0., 0.], [1., 3., 0., 0.]])
    targets = torch.tensor([
        [[2, 2], [2, 3], [0, 0], [0, 0]],
        [[2, 3], [2, 3], [0, 0], [0, 0]],
    ], dtype=torch.long)
    weights = torch.tensor([
        [[1., 2.], [3., 1.], [0., 0.], [0., 0.]],
        [[2., 1.], [1., 2.], [0., 0.], [0., 0.]],
    ])
    activity = torch.tensor([0., 0., 12., 6.])
    source = torch.tensor([-1, -2, 0, 1], dtype=torch.long)
    return spikes, targets, weights, activity, source


def test_ambiguous_hits_duplicates_and_competition():
    spikes, targets, weights, activity, source = routing_inputs()
    result = source_mass(spikes, targets, weights, activity, source)
    # Destination 2, source 0: contributions 2*1, 2*2, 1*3.
    # Destination 3, source 1: contributions 1*1, 3*2.
    expected = torch.tensor([[8., 4., 0., 0.], [6./7., 36./7., 0., 0.]])
    torch.testing.assert_close(result, expected)


def test_proportional_mass_with_multiple_transmitters():
    spikes = torch.tensor([[2., 1., 3.]])
    targets = torch.tensor([[[2, 2], [2, 0], [2, 0]]])
    weights = torch.tensor([[[1., 2.], [3., 0.], [2., 0.]]])
    activity = torch.tensor([0., 0., 30.])
    source = torch.tensor([-1, -2, 0])
    # Numerators 6, 3, 6 sum to 15. Duplicate edges both count.
    torch.testing.assert_close(
        source_mass(spikes, targets, weights, activity, source),
        torch.tensor([[12., 6., 12.]]),
    )


def test_ignored_sources_and_mass_conservation():
    spikes, targets, weights, activity, source = routing_inputs()
    activity[:2] = torch.tensor([100., 200.])
    result = source_mass(spikes, targets, weights, activity, source)
    torch.testing.assert_close(result.sum(), activity[source >= 0].sum())
    assert result.shape == spikes.shape


def test_post_address_renaming_invariance():
    spikes, targets, weights, activity, source = routing_inputs()
    expected = source_mass(spikes, targets, weights, activity, source)
    # permutation[old address] is its new address. Presynaptic indices stay fixed.
    permutation = torch.tensor([2, 0, 3, 1])
    renamed_activity = torch.empty_like(activity)
    renamed_source = torch.empty_like(source)
    renamed_activity[permutation] = activity
    renamed_source[permutation] = source
    result = source_mass(spikes, permutation[targets], weights, renamed_activity, renamed_source)
    torch.testing.assert_close(result, expected)


def test_winner_without_transmitters_rejected():
    spikes, targets, weights, activity, source = routing_inputs()
    weights[0].zero_()
    with pytest.raises(ValueError):
        source_mass(spikes, targets, weights, activity, source)


@pytest.mark.parametrize("field", [0, 1, 2, 3, 4])
def test_invalid_shape_rejected(field):
    inputs = list(routing_inputs())
    inputs[field] = inputs[field].unsqueeze(0)
    with pytest.raises(ValueError):
        source_mass(*inputs)


@pytest.mark.parametrize("field", [0, 2, 3])
def test_nan_rejected(field):
    inputs = list(routing_inputs())
    inputs[field].reshape(-1)[0] = float('nan')
    with pytest.raises(ValueError):
        source_mass(*inputs)


@pytest.mark.parametrize("field,value", [(1, -1), (1, 4), (4, -3), (4, 2)])
def test_out_of_bounds_rejected(field, value):
    inputs = list(routing_inputs())
    inputs[field].reshape(-1)[0] = value
    with pytest.raises(ValueError):
        source_mass(*inputs)
