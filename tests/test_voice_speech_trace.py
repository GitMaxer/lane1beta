"""Regressions for source-grounded zone traces used by speech decoding."""

from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.speech_trace import grounded_zone_trace
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE


def _frame(tick, activity, sources, afferents):
    return SimpleNamespace(
        tick_id=tick,
        mesh_activity=torch.tensor([activity], dtype=torch.float32),
        mesh_final_source=torch.tensor([sources], dtype=torch.int64),
        zone_afferents=torch.tensor(afferents, dtype=torch.float32),
    )


def test_empty_frames_return_zero_trace_with_requested_shape():
    result = grounded_zone_trace([], n_zones=2, width=3, bins=4)

    assert tuple(result.shape) == (4, 2, 3)
    assert torch.count_nonzero(result) == 0


def test_activity_is_grounded_in_winning_zone_afferents_only():
    frame = _frame(
        1, [2.0, 9.0, 8.0], [0, -2, -1],
        [
            [[1.0, 2.0]],
            [[100.0, 200.0]],
        ],
    )

    result = grounded_zone_trace([frame], n_zones=2, width=2, bins=1)

    expected = torch.tensor([[[2.0, 4.0], [0.0, 0.0]]])
    torch.testing.assert_close(result, expected)


def test_trace_switches_zones_in_tick_order():
    frames = [
        _frame(10, [2.0, 0.0], [0, -1], [[[1.0, 0.0]], [[0.0, 3.0]]]),
        _frame(11, [0.0, 4.0], [-1, 1], [[[1.0, 0.0]], [[0.0, 3.0]]]),
    ]

    result = grounded_zone_trace(frames, n_zones=2, width=2, bins=2)

    expected = torch.tensor([
        [[2.0, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [0.0, 12.0]],
    ])
    torch.testing.assert_close(result, expected)


def test_recurrent_and_silent_sources_do_not_create_events():
    frame = _frame(
        1, [7.0, 8.0, 9.0], [-2, -1, -2],
        [[[1.0, 2.0]], [[3.0, 4.0]]],
    )

    result = grounded_zone_trace([frame], n_zones=2, width=2, bins=1)

    assert torch.count_nonzero(result) == 0


def test_mixed_source_cells_contribute_only_to_their_own_zone():
    frame = _frame(
        1, [1.0, 2.0, 100.0, 200.0], [0, 1, -1, -2],
        [[[2.0, 3.0]], [[5.0, 7.0]]],
    )

    result = grounded_zone_trace([frame], n_zones=2, width=2, bins=1)

    expected = torch.tensor([[[2.0, 3.0], [10.0, 14.0]]])
    torch.testing.assert_close(result, expected)


def test_out_of_order_ticks_are_rejected():
    frames = [
        _frame(2, [1.0], [0], [[[1.0]], [[1.0]]]),
        _frame(1, [1.0], [1], [[[1.0]], [[1.0]]]),
    ]

    with pytest.raises(ValueError, match="order|tick"):
        grounded_zone_trace(frames, n_zones=2, width=1, bins=2)


@pytest.mark.parametrize("sources", [[2], [-3]])
def test_invalid_source_ids_are_rejected(sources):
    frame = _frame(1, [1.0], sources, [[[1.0]], [[1.0]]])

    with pytest.raises(ValueError, match="source"):
        grounded_zone_trace([frame], n_zones=2, width=1, bins=1)


@pytest.mark.parametrize("field", ["mesh_activity", "mesh_final_source", "zone_afferents"])
def test_missing_frame_fields_are_rejected(field):
    frame = _frame(1, [1.0], [0], [[[1.0]], [[1.0]]])
    delattr(frame, field)

    with pytest.raises(ValueError, match="field|frame|missing"):
        grounded_zone_trace([frame], n_zones=2, width=1, bins=1)


def test_non_finite_frame_data_are_rejected():
    frame = _frame(1, [float("nan")], [0], [[[1.0]], [[1.0]]])

    with pytest.raises(ValueError, match="finite|NaN|non-finite"):
        grounded_zone_trace([frame], n_zones=2, width=1, bins=1)


@pytest.mark.parametrize("field,value", [
    ("mesh_activity", torch.ones(2, 1)),
    ("mesh_final_source", torch.tensor([0], dtype=torch.int64)),
    ("zone_afferents", torch.ones(2, 1, 2)),
])
def test_invalid_frame_shapes_are_rejected(field, value):
    frame = _frame(1, [1.0], [0], [[[1.0]], [[1.0]]])
    setattr(frame, field, value)

    with pytest.raises(ValueError, match="shape|dimension|width"):
        grounded_zone_trace([frame], n_zones=2, width=1, bins=1)


def test_real_moe_zone_afferents_capture_only_active_zones_and_clone_per_tick():
    cortex = SparselyGatedCorticalMoE(
        n_columns=3, neurons_per_column=32, n_in=8, seed=7301)
    for column in cortex.columns:
        column.pyr.cfg.stochastic = False
    x_first = torch.linspace(0.1, 0.8, 8).unsqueeze(0)
    x_second = torch.linspace(0.8, 0.1, 8).unsqueeze(0)

    assert getattr(cortex, "capture_zone_afferents", False) is False
    disabled = cortex.step(x_first, learn=False, route_lock_ids=[0, 1])
    assert disabled.zone_event_frames[0].zone_afferents is None

    cortex.capture_zone_afferents = True
    first = cortex.step(x_first, learn=False, route_lock_ids=[0, 1])
    first_frame = first.zone_event_frames[0]
    assert tuple(first_frame.zone_afferents.shape) == (3, 1, 8)
    first_snapshot = first_frame.zone_afferents.clone()
    first_active = set(first.active_expert_ids)
    assert first_active == {0, 1}
    for zone, column in enumerate(cortex.columns):
        if zone in first_active:
            torch.testing.assert_close(first_frame.zone_afferents[zone], column._last_x_ff)
        else:
            assert torch.count_nonzero(first_frame.zone_afferents[zone]) == 0

    second = cortex.step(x_second, learn=False, route_lock_ids=[0, 1])
    second_frame = second.zone_event_frames[0]
    second_active = set(second.active_expert_ids)
    assert second_active == {0, 1}
    for zone, column in enumerate(cortex.columns):
        if zone in second_active:
            torch.testing.assert_close(second_frame.zone_afferents[zone], column._last_x_ff)
        else:
            assert torch.count_nonzero(second_frame.zone_afferents[zone]) == 0
    assert torch.equal(first_frame.zone_afferents, first_snapshot)
    assert not torch.equal(first_snapshot, second_frame.zone_afferents)
