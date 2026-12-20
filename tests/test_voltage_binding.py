from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language.cell_binding import bind_voltage


def _frame(tick=1, *, zones=1, width=8):
    spikes = torch.zeros(zones, 1, width)
    mass = torch.zeros(zones, width)
    rows = {}
    for zone in range(zones):
        rows[zone] = (torch.empty(0, dtype=torch.long),
                      torch.empty(0, 2, 64), torch.empty(0, 2, 64),
                      torch.empty(0, 2, 64))
    return SimpleNamespace(tick_id=tick, spikes_by_zone=spikes,
                           cell_source_mass=mass, voltage_rows=rows)


def _set_zone(frame, zone, ids, masses, *, now=None, prior=None, rotated=None):
    ids = torch.tensor(ids, dtype=torch.long)
    frame.spikes_by_zone[zone, 0, ids] = 1
    frame.cell_source_mass[zone, ids] = torch.tensor(masses, dtype=torch.float32)
    shape = (len(ids), 2, 64)
    now = torch.zeros(shape) if now is None else now
    prior = torch.zeros(shape) if prior is None else prior
    rotated = torch.zeros(shape) if rotated is None else rotated
    frame.voltage_rows[zone] = (ids, now, prior, rotated)


def _signed(*, on=(), off=()):
    value = torch.zeros(128)
    for i, amount in on:
        value[i] += amount
    for i, amount in off:
        value[64 + i] += amount
    return F.normalize(value, dim=0)


def test_active_sender_gate_and_mass_are_applied_per_cell_before_zone_pooling():
    frame = _frame(zones=2, width=12)
    now0 = torch.zeros(2, 2, 64)
    now1 = torch.zeros(2, 2, 64)
    # Cell 2 sends two units in zone 0; cell 8 spikes but has no final-source
    # Mesh mass. Its deliberately huge voltage must be gated out.
    now0[0, 0, 5] = 1
    now0[1, 0, 9] = 1000
    # A different active cell in zone 1 carries an opposing contribution.
    now1[0, 0, 5] = -2
    now1[1, 0, 11] = 1000
    _set_zone(frame, 0, [2, 8], [2, 0], now=now0)
    _set_zone(frame, 1, [3, 11], [1, 0], now=now1)

    # ON and OFF contributions remain separate even at the same coordinate;
    # summing zones first would cancel them. The inactive spikers contribute 0.
    expected = _signed(on=[(5, 2)], off=[(5, 2)])
    torch.testing.assert_close(bind_voltage((frame,)), expected)


def test_contact_and_carrier_select_their_own_voltage_channels():
    frame = _frame()
    now = torch.zeros(1, 2, 64)
    now[0, 0, 4] = 2
    now[0, 1, 7] = -3
    _set_zone(frame, 0, [1], [0.5], now=now)

    torch.testing.assert_close(
        bind_voltage((frame,), representation="contact"),
        _signed(on=[(4, 1)]),
    )
    torch.testing.assert_close(
        bind_voltage((frame,), representation="carrier"),
        _signed(off=[(7, 1.5)]),
    )


def test_current_past_and_rotated_history_controls_are_distinct():
    frame = _frame()
    now = torch.zeros(1, 2, 64)
    prior = torch.zeros_like(now)
    rotated = torch.zeros_like(now)
    now[0, 0, 1] = 1
    prior[0, 0, 2] = 1
    rotated[0, 0, 3] = -1
    now[0, 1, 10] = 2
    prior[0, 1, 11] = -2
    rotated[0, 1, 12] = 2
    _set_zone(frame, 0, [4], [1], now=now, prior=prior, rotated=rotated)

    torch.testing.assert_close(bind_voltage((frame,), history="current"),
                               _signed(on=[(1, 1)]))
    torch.testing.assert_close(bind_voltage((frame,), history="past"),
                               _signed(on=[(2, 1)]))
    torch.testing.assert_close(bind_voltage((frame,), history="rotate"),
                               _signed(on=[(1, 1)], off=[(3, 1)]))
    torch.testing.assert_close(bind_voltage((frame,), history="intact"),
                               _signed(on=[(1, 1), (2, 1)]))
    # The same history controls must apply independently to the carrier lane.
    torch.testing.assert_close(
        bind_voltage((frame,), representation="carrier", history="past"),
        _signed(off=[(11, 2)]),
    )


def test_invalid_cell_binding_and_physical_order_are_rejected():
    frame = _frame()
    _set_zone(frame, 0, [2], [1])
    ids, now, prior, rotated = frame.voltage_rows[0]
    frame.voltage_rows[0] = (torch.tensor([3]), now, prior, rotated)
    with pytest.raises(ValueError, match="voltage"):
        bind_voltage((frame,))

    frame = _frame()
    _set_zone(frame, 0, [2], [1])
    frame.voltage_rows.pop(0)
    with pytest.raises(ValueError, match="voltage"):
        bind_voltage((frame,))

    frame = _frame()
    _set_zone(frame, 0, [2], [1])
    frame.voltage_rows[0][1][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="voltage"):
        bind_voltage((frame,))

    first, second = _frame(2), _frame(1)
    with pytest.raises(ValueError, match="voltage"):
        bind_voltage((first, second))
    with pytest.raises(ValueError, match="voltage"):
        bind_voltage((_frame(1), _frame(1)))
    with pytest.raises(ValueError, match="scope"):
        bind_voltage((_frame(),), representation="unknown")
    with pytest.raises(ValueError, match="scope"):
        bind_voltage((_frame(),), history="unknown")


def test_silent_frame_returns_zero_without_reusing_activity():
    silent = _frame()
    assert torch.equal(bind_voltage((silent,)), torch.zeros(128))

    active = _frame(1)
    now = torch.zeros(1, 2, 64)
    now[0, 0, 6] = 1
    _set_zone(active, 0, [1], [1], now=now)
    torch.testing.assert_close(bind_voltage((active,)), _signed(on=[(6, 1)]))
    torch.testing.assert_close(bind_voltage((_frame(2),)), torch.zeros(128))
