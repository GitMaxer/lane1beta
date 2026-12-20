from types import SimpleNamespace

import pytest
import torch

from ziwago.cortex.voltage_trace import advance_trace


def _cfg(**overrides):
    values = dict(dt=1.0, tau_d=2.0, tau_d_apical=3.0, c_m=1.0, g_l=0.25)
    values.update(overrides)
    return SimpleNamespace(**values)


def _factors(n, *, down=None, reset=None, **overrides):
    defaults = {
        "d_keep": 0.5,
        "a_keep": 0.5,
        "s_keep": 0.5,
        "d_from_s": 0.25,
        "a_from_s": 0.25,
        "s_from_d": 0.5,
        "s_from_a": 0.5,
    }
    defaults.update(overrides)
    result = {key: torch.full((1, n), value) for key, value in defaults.items()}
    result["down"] = torch.zeros((1, n), dtype=torch.bool) if down is None else down
    result["reset"] = torch.zeros((1, n), dtype=torch.bool) if reset is None else reset
    return result


def _ids_as_list(ids):
    return ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)


def test_advance_trace_matches_hand_computed_recurrence_and_outputs():
    # N=2, K=1, D=1. Every term in D/A/S is distinguishable by inspection.
    state = {
        "d": torch.tensor([[[2.0]], [[4.0]]]),
        "a": torch.tensor([[[6.0]], [[8.0]]]),
        "s": torch.tensor([[[10.0]], [[12.0]]]),
        "tick": 0,
    }
    injection = torch.tensor([[[3.0]], [[5.0]]])
    spikes = torch.tensor([[1.0, 0.0]])
    factors = _factors(2)

    ids, current, previous, rotated = advance_trace(
        state, 1, injection, spikes, factors, _cfg())

    # D = .5 Dprev + .25 Sprev + injection; A = .5 Aprev + .25 Sprev.
    expected_d = torch.tensor([[[6.5]], [[10.0]]])
    expected_a = torch.tensor([[[5.5]], [[7.0]]])
    expected_s = 0.5 * torch.tensor([[[10.0]], [[12.0]]]) + 0.5 * expected_d + 0.5 * expected_a
    expected_current = injection * 0.5
    expected_previous = expected_s - expected_current

    assert _ids_as_list(ids) == [0]
    torch.testing.assert_close(state["d"], expected_d)
    torch.testing.assert_close(state["a"], expected_a)
    torch.testing.assert_close(state["s"], expected_s)
    assert state["tick"] == 1
    torch.testing.assert_close(current, expected_current[:1])
    torch.testing.assert_close(previous, expected_previous[:1])
    torch.testing.assert_close(rotated, expected_previous.roll(1, dims=0)[:1])


def test_skipped_ticks_analytically_decay_state_before_current_step():
    state = {
        "d": torch.full((1, 1, 1), 8.0),
        "a": torch.full((1, 1, 1), 9.0),
        "s": torch.full((1, 1, 1), 4.0),
        "tick": 1,
    }
    cfg = _cfg()
    factors = _factors(1, d_keep=1.0, a_keep=1.0, s_keep=1.0,
                       d_from_s=0.0, a_from_s=0.0,
                       s_from_d=0.0, s_from_a=0.0)

    advance_trace(state, 4, torch.zeros((1, 1, 1)), torch.zeros((1, 1)), factors, cfg)

    # Ticks 2 and 3 were skipped: D/A relax for 2 ms; S leaks with tau=Cm/gL=4 ms.
    torch.testing.assert_close(state["d"], torch.tensor([[[8.0 * torch.exp(torch.tensor(-1.0))]]]))
    torch.testing.assert_close(state["a"], torch.tensor([[[9.0 * torch.exp(torch.tensor(-2.0 / 3.0))]]]))
    torch.testing.assert_close(state["s"], torch.tensor([[[4.0 * torch.exp(torch.tensor(-0.5))]]]))
    assert state["tick"] == 4


@pytest.mark.parametrize("tick", [4, 3])
def test_repeated_or_backward_tick_is_rejected(tick):
    state = {"d": torch.zeros((1, 1, 1)), "a": torch.zeros((1, 1, 1)),
             "s": torch.zeros((1, 1, 1)), "tick": 4}
    with pytest.raises(ValueError):
        advance_trace(state, tick, torch.zeros((1, 1, 1)), torch.zeros((1, 1)),
                      _factors(1), _cfg())


def test_down_holds_soma_and_reset_clears_after_reading_current_step():
    state = {"d": torch.ones((2, 1, 1)), "a": torch.ones((2, 1, 1)),
             "s": torch.tensor([[[7.0]], [[11.0]]]), "tick": 0}
    spikes = torch.tensor([[0.0, 1.0]])
    factors = _factors(2, down=torch.tensor([[True, False]]),
                       reset=torch.tensor([[False, True]]))

    ids, _, previous, _ = advance_trace(state, 1, torch.zeros((2, 1, 1)), spikes, factors, _cfg())
    assert ids.tolist()==[1] and previous.item()>0

    assert state["s"][0, 0, 0].item() == pytest.approx(7.0)
    assert state["s"][1, 0, 0].item() == pytest.approx(0.0)


def test_first_quiet_tick_preserves_existing_voltage_state():
    state = {"d": torch.full((1, 1, 1), 2.0), "a": torch.full((1, 1, 1), 3.0),
             "s": torch.full((1, 1, 1), 4.0), "tick": 0}
    ids, current, previous, _ = advance_trace(
        state, 1, torch.zeros((1, 1, 1)), torch.zeros((1, 1)),
        _factors(1), _cfg())

    assert _ids_as_list(ids) == []
    assert current.shape == (0, 1, 1)
    assert previous.shape == (0, 1, 1)
    assert state["d"].item() != 0.0
    assert state["a"].item() != 0.0
    assert state["s"].item() != 0.0
    assert state["tick"] == 1


def test_snapshot_outputs_do_not_alias_mutable_state():
    state = {"d": torch.ones((2, 1, 1)), "a": torch.full((2, 1, 1), 2.0),
             "s": torch.full((2, 1, 1), 3.0), "tick": 0}
    ids, current, previous, rotated = advance_trace(
        state, 1, torch.full((2, 1, 1), 4.0), torch.ones((1, 2)),
        _factors(2), _cfg())
    snapshots = [value.clone() for value in (current, previous, rotated)]

    state["d"].zero_()
    state["a"].zero_()
    state["s"].zero_()

    assert _ids_as_list(ids) == [0, 1]
    for actual, expected in zip((current, previous, rotated), snapshots):
        torch.testing.assert_close(actual, expected)
