from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.chemistry.agents import ExtendedChemistry
from ziwago.chemistry.modulators import NeuroChemistry
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.config import ChemistryCfg


def _agent_input():
    return dict(spikes=0.4, stress=0.3, arousal=0.7, social=0.6,
                threat=0.2, damage=0.1)


def test_extended_chemistry_is_independent_of_timestep_partition():
    small_steps = ExtendedChemistry()
    one_step = ExtendedChemistry()
    for _ in range(10):
        small_steps.update(**_agent_input(), dt_ms=1.0)
    one_step.update(**_agent_input(), dt_ms=10.0)

    for name, value in vars(small_steps.l).items():
        assert value == pytest.approx(getattr(one_step.l, name), rel=1e-6, abs=1e-8), name
    assert one_step.l.glycine == 0.5
    assert one_step.l.aea == 0.4


def test_extended_chemistry_enforces_documented_bounds_and_nonnegative_glutamine():
    chemistry = ExtendedChemistry()
    levels = chemistry.update(spikes=20.0, stress=4.0, arousal=5.0,
                              social=4.0, threat=5.0, damage=5.0,
                              dt_ms=1000.0)
    assert all(math.isfinite(value) and 0.0 <= value <= 2.0
               for value in vars(levels).values())
    assert levels.glutamine >= 0.0


@pytest.mark.parametrize("input_name", [
    "spikes", "stress", "arousal", "social", "threat", "damage",
])
@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")])
def test_extended_chemistry_rejects_nonfinite_inputs_without_state_mutation(
        input_name, invalid_value):
    chemistry = ExtendedChemistry()
    before = vars(chemistry.l).copy()
    inputs = _agent_input()
    inputs[input_name] = invalid_value

    with pytest.raises(ValueError, match="finite"):
        chemistry.update(**inputs)

    assert vars(chemistry.l) == before


def test_extended_chemistry_disinhibition_has_baseline_zero_and_correct_direction():
    chemistry = ExtendedChemistry()
    assert chemistry.disinhibition() == pytest.approx(0.0)
    chemistry.l.enkephalin = 2.0
    chemistry.l.beta_endorphin = 2.0
    assert chemistry.disinhibition() > 0.9


def test_neurochemistry_continuous_inputs_scale_with_elapsed_time():
    split = NeuroChemistry(ChemistryCfg())
    joined = NeuroChemistry(ChemistryCfg())
    for _ in range(10):
        split.update(activity=0.0, rpe=0.0, novelty=0.4, attention=0.6,
                     drive=0.4, stress=0.0, spikes=0.0, dt_ms=1.0)
    joined.update(activity=0.0, rpe=0.0, novelty=0.4, attention=0.6,
                   drive=0.4, stress=0.0, spikes=0.0, dt_ms=10.0)
    assert joined.s.ne == pytest.approx(split.s.ne, rel=1e-6, abs=1e-8)
    assert joined.s.ach == pytest.approx(split.s.ach, rel=1e-6, abs=1e-8)


def test_neurochemistry_zero_duration_is_a_noop_and_invalid_dt_is_rejected():
    chemistry = NeuroChemistry(ChemistryCfg())
    chemistry.s.ach = 0.7
    before = vars(chemistry.s).copy()
    ticks = (chemistry.ticks_awake, chemistry.ticks_asleep)
    chemistry.update(activity=1.0, rpe=1.0, novelty=1.0, attention=1.0,
                     drive=1.0, stress=1.0, spikes=1.0, dt_ms=0.0)
    assert vars(chemistry.s) == before
    assert (chemistry.ticks_awake, chemistry.ticks_asleep) == ticks
    with pytest.raises(ValueError):
        chemistry.update(activity=0.0, rpe=0.0, novelty=0.0, attention=0.0,
                         drive=0.0, stress=0.0, spikes=0.0, dt_ms=float("nan"))


def test_ecb_exact_relaxation_is_stable_and_timestep_partition_invariant():
    split = NeuroChemistry(ChemistryCfg())
    joined = NeuroChemistry(ChemistryCfg())
    for _ in range(10):
        split.ecb_update(ca_mean=0.9, dt_ms=1.0)
    joined.ecb_update(ca_mean=0.9, dt_ms=10.0)
    assert joined.s.ecb == pytest.approx(split.s.ecb, rel=1e-6, abs=1e-8)
    joined.s.ecb = 1.0
    joined.ecb_update(ca_mean=0.0, dt_ms=1200.0)
    assert 0.0 <= joined.s.ecb <= 1.2


@pytest.mark.parametrize("input_name", [
    "activity", "rpe", "novelty", "attention", "drive", "stress", "spikes",
])
def test_neurochemistry_rejects_nonfinite_inputs_before_mutation(input_name):
    chemistry = NeuroChemistry(ChemistryCfg())
    before = vars(chemistry.s).copy()
    ticks = (chemistry.ticks_awake, chemistry.ticks_asleep)
    inputs = dict(activity=0.2, rpe=-0.1, novelty=0.3, attention=0.4,
                  drive=0.5, stress=0.2, spikes=0.6)
    inputs[input_name] = float("nan")

    with pytest.raises(ValueError, match="finite scalars"):
        chemistry.update(**inputs)

    assert vars(chemistry.s) == before
    assert (chemistry.ticks_awake, chemistry.ticks_asleep) == ticks


@pytest.mark.parametrize("ca_mean", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_ecb_update_rejects_invalid_calcium_without_mutating_state(ca_mean):
    chemistry = NeuroChemistry(ChemistryCfg())
    chemistry.s.ecb = 0.4

    with pytest.raises(ValueError, match="ca_mean"):
        chemistry.ecb_update(ca_mean=ca_mean)

    assert chemistry.s.ecb == 0.4


def test_ecb_update_handles_large_finite_calcium_without_sigmoid_overflow():
    chemistry = NeuroChemistry(ChemistryCfg())

    value = chemistry.ecb_update(ca_mean=1e308, dt_ms=1.0)

    assert math.isfinite(value)
    assert 0.0 <= value <= 1.2


def test_volume_fields_use_elapsed_time_and_remain_nonnegative_for_large_steps():
    import torch

    split = VolumeTransmission(n=8, radius=2)
    joined = VolumeTransmission(n=8, radius=2)
    ca = torch.full((1, 8), 0.8)
    spikes = torch.ones((1, 8))
    for _ in range(10):
        split.step(ca, spikes, dt_ms=1.0)
    joined.step(ca, spikes, dt_ms=10.0)
    torch.testing.assert_close(joined.no, split.no, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(joined.h2s, split.h2s, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(joined.ecb_field, split.ecb_field, rtol=1e-6, atol=1e-7)
    assert torch.allclose(joined.attract_dur, torch.full((8,), 10.0))

    joined.step(torch.zeros_like(ca), torch.zeros_like(spikes), dt_ms=1200.0)
    assert torch.isfinite(joined.no).all() and torch.all(joined.no >= 0.0)
    assert torch.isfinite(joined.h2s).all() and torch.all(joined.h2s >= 0.0)
    assert torch.isfinite(joined.ecb_field).all()


def test_volume_h2s_field_is_bounded_and_mutual_state_validation_is_visible():
    import torch

    volume = VolumeTransmission(n=4, radius=1)
    ca = torch.ones((1, 4))
    spikes = torch.ones((1, 4))
    volume.step(ca, spikes, dt_ms=10_000.0)
    assert bool(torch.all(volume.h2s >= 0.0))
    assert bool(torch.all(volume.h2s <= 1.0))

    before = volume.h2s.clone()
    volume.h2s = torch.full((4,), 1.5)
    with pytest.raises(ValueError, match="h2s state"):
        volume._match_batch_state(1, device=torch.device("cpu"),
                                  dtype=torch.float32)
    assert bool(torch.equal(volume.h2s, torch.full((4,), 1.5)))


def test_volume_zero_duration_does_not_apply_an_instantaneous_source():
    import torch

    volume = VolumeTransmission(n=4, radius=1)
    before = (volume.no.clone(), volume.h2s.clone(), volume.ecb_field.clone(),
              volume.attract_dur.clone(), volume.last_eject.clone())
    volume.step(torch.ones((1, 4)), torch.ones((1, 4)), dt_ms=0.0)
    for current, previous in zip(
            (volume.no, volume.h2s, volume.ecb_field, volume.attract_dur, volume.last_eject),
            before):
        torch.testing.assert_close(current, previous, rtol=0, atol=0)
    with pytest.raises(ValueError):
        volume.step(torch.zeros((1, 4)), torch.zeros((1, 4)), dt_ms=-1.0)


def test_volume_fields_do_not_generate_ecb_in_silence():
    import torch

    volume = VolumeTransmission(n=4, radius=1)
    volume.step(torch.zeros((1, 4)), torch.zeros((1, 4)), dt_ms=1000.0)

    torch.testing.assert_close(volume.ecb_field, torch.zeros_like(volume.ecb_field))


def test_volume_chemistry_preserves_independent_trajectory_batch():
    import torch

    volume = VolumeTransmission(n=4, radius=1)
    ca = torch.tensor([[1.0, 0.0, 0.8, 0.0],
                       [0.0, 0.0, 0.0, 0.0]])
    spikes = torch.tensor([[1.0, 0.0, 1.0, 0.0],
                           [0.0, 0.0, 0.0, 0.0]])

    no = volume.step(ca, spikes, dt_ms=1.0)

    assert tuple(no.shape) == (2, 4)
    assert float(no[0].sum()) > 0.0
    assert float(no[1].sum()) == 0.0
    assert float(volume.ecb_field[0].sum()) > 0.0
    assert float(volume.ecb_field[1].sum()) == 0.0
    assert float(volume.h2s[0].sum()) > 0.0
    assert float(volume.h2s[1].sum()) == 0.0
    fields = volume.zone_fields(0, 4)
    assert tuple(fields["no_ltp"].shape) == (2, 4)
    assert float(fields["no_ltp"][0].max()) == pytest.approx(1.0)
    assert float(fields["no_ltp"][1].max()) == 0.0

    with pytest.raises(ValueError, match="cannot collapse or merge independent trajectories"):
        volume.step(torch.zeros((1, 4)), torch.zeros((1, 4)), dt_ms=1.0)
