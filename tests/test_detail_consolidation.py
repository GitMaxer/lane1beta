"""Independent numerical contracts for grouped detail consolidation moments."""

from itertools import product

import pytest
import torch

from ziwago.cognition.language.detail_consolidation import match_fields, moments


def test_assignment_identifies_transposition_without_order_or_index_cue():
    concepts=torch.tensor([[7,2],[9,2],[7,4],[9,4]])
    u=torch.nn.functional.one_hot(concepts,64).float()
    for fields,expected in ((u,[0,1]),(u.flip(1),[1,0])):
        order,contrast=match_fields(fields,concepts)
        assert order.tolist()==expected
        assert (contrast.max(1).values==1).all()
    with pytest.raises(ValueError):
        match_fields(u,concepts[:,[0,0]])
    with pytest.raises(ValueError):
        match_fields(u[:,[1,1]],concepts)
    with pytest.raises(ValueError):
        match_fields(torch.zeros_like(u),concepts)


def _data(*, unique=False):
    n, t, width = 4, 2, 3
    generator = torch.Generator().manual_seed(41)
    history = torch.randn(n, t, width, generator=generator)
    gains = torch.rand(n, t, 3, generator=generator)
    gains[:, 0] = 0
    traces = torch.randn(n, 3, 64, generator=generator)
    labels = torch.zeros(n, t, 2)
    labels[..., 0] = 1
    labels[0, 1, 0] = 0
    labels[0, 1, 1] = 1
    if unique:
        groups = torch.arange(n, dtype=torch.long)[:, None].expand(n, 3).clone()
    else:
        groups = torch.tensor([[0, 10, 20], [0, 11, 20],
                               [1, 10, 21], [1, 11, 21]], dtype=torch.long)
    return history, gains, traces, groups, labels


def _enumerated_moments(history, gains, traces, groups, labels):
    """Directly enumerate the independent empirical draw for every detail field."""
    n, t, width = history.shape
    expected_xx = torch.zeros(width + 192, width + 192, dtype=torch.float64)
    expected_xy = torch.zeros(width + 192, labels.shape[-1], dtype=torch.float64)
    for episode in range(n):
        for step in range(t):
            if not gains[episode, step].count_nonzero():
                # The physical onset row has no detail read, so draws cannot
                # change its feature vector; include it once in the average.
                draws = [tuple([None] * 3)]
            else:
                choices = []
                for field in range(3):
                    members = (groups[:, field] == groups[episode, field]).nonzero().flatten()
                    choices.append(members.tolist())
                draws = product(*choices)
            event_xx = torch.zeros_like(expected_xx)
            event_xy = torch.zeros_like(expected_xy)
            count = 0
            for selection in draws:
                feature = torch.zeros(width + 192, dtype=torch.float64)
                feature[:width] = history[episode, step].double()
                if selection[0] is not None:
                    for field, selected_episode in enumerate(selection):
                        start = width + 64 * field
                        feature[start:start + 64] = (
                            gains[episode, step, field].double()
                            * traces[selected_episode, field].double())
                event_xx += torch.outer(feature, feature)
                event_xy += feature[:, None] * labels[episode, step].double()[None, :]
                count += 1
            expected_xx += event_xx / count
            expected_xy += event_xy / count
    return expected_xx, expected_xy


def test_moments_match_direct_enumeration_of_independent_field_draws():
    data = _data()
    actual_xx, actual_xy = moments(*data)
    expected_xx, expected_xy = _enumerated_moments(*data)

    torch.testing.assert_close(actual_xx, expected_xx, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(actual_xy, expected_xy, rtol=1e-10, atol=1e-10)


def test_unique_groups_equal_unmarginalized_original_features():
    history, gains, traces, groups, labels = _data(unique=True)
    actual_xx, actual_xy = moments(history, gains, traces, groups, labels)
    raw = torch.cat((history.double(), (gains.double()[..., None] * traces.double()[:, None]).flatten(2)), 2)
    rows = raw.flatten(0, 1).double()

    torch.testing.assert_close(actual_xx, rows.T @ rows, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(actual_xy, rows.T @ labels.flatten(0, 1).double(),
                               rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("mutation", [
    "gain_shape", "trace_shape", "group_dtype", "multilabel", "nonbinary",
    "gain_range", "zero_trace", "nonfinite_history", "onset_gain",
])
def test_moments_reject_invalid_or_incomplete_observations(mutation):
    history, gains, traces, groups, labels = _data()
    if mutation == "gain_shape":
        gains = gains[:, :, :2]
    elif mutation == "trace_shape":
        traces = traces[:, :2]
    elif mutation == "group_dtype":
        groups = groups.float()
    elif mutation == "multilabel":
        labels[0, 1] = 1
    elif mutation == "nonbinary":
        labels[0, 1, 0] = 0.5
        labels[0, 1, 1] = 0.5
    elif mutation == "gain_range":
        gains[0, 1, 0] = 1.1
    elif mutation == "zero_trace":
        traces[0, 0].zero_()
    elif mutation == "nonfinite_history":
        history[0, 1, 0] = float("nan")
    elif mutation == "onset_gain":
        gains[0, 0, 0] = 0.2

    with pytest.raises(ValueError):
        moments(history, gains, traces, groups, labels)

