from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig


@dataclass
class _StepResult:
    zone_event_frames: tuple
    active_expert_ids: list
    active_expert_names: list
    combined_spikes: torch.Tensor
    combined_l5_drive: torch.Tensor
    combined_formal_l5_drive: torch.Tensor
    gating_weights: torch.Tensor
    spike_count_window: torch.Tensor
    mean_somatic_fep_error: float = 0.1
    mean_apical_fep_error: float = 0.2
    dwell_telemetry: dict | None = None


class _Fixture(IntegratedOrganism):
    """Use the production present() method with only tick() replaced."""

    def __init__(self, sources, *, fail_at=None, ticks_per_token=4):
        self.cfg = IntegrationConfig(ticks_per_token=ticks_per_token)
        self.training_active = True
        self.sources = list(sources)
        self.fail_at = fail_at
        self.calls = []

    def tick(self, core, x, **kwargs):
        index = len(self.calls)
        self.calls.append(dict(kwargs))
        if index == self.fail_at:
            raise RuntimeError("stub tick failure")
        source = self.sources[index]
        frame = SimpleNamespace(
            tick_id=40 + index,
            mesh_winner_zones=torch.tensor([0]),  # proposal alone must not stop
            mesh_final_source=torch.tensor([source]),
        )
        value = float(index + 1)
        return _StepResult(
            zone_event_frames=(frame,),
            active_expert_ids=[0, 1],
            active_expert_names=["a", "b"],
            combined_spikes=torch.full((1, 2), value),
            combined_l5_drive=torch.full((1, 1), value * 2),
            combined_formal_l5_drive=torch.full((1, 1), value * 3),
            gating_weights=torch.tensor([value, value * 2]),
            spike_count_window=torch.tensor([value]),
        )


def _core():
    return SimpleNamespace(
        chemistry=SimpleNamespace(phase="awake"),
        spiking_language_loop=SimpleNamespace(
            _final_zonal_source_mask=lambda frame: frame.mesh_final_source >= 0),
    )


def test_zone_proposal_with_final_recurrent_source_does_not_stop():
    life = _Fixture([-2, -2, -2, -2])

    out = life.present(_core(), torch.zeros(1, 2), plastic_override=False,
                       stop_on_zonal_event=True)

    assert len(life.calls) == 4
    assert out.dwell_telemetry["actual_ticks"] == 4
    assert out.dwell_telemetry["first_valid_event_tick"] is None
    assert out.dwell_telemetry["stopped_on_event"] is False
    assert len(out.zone_event_frames) == 4


def test_final_zonal_source_stops_and_aggregates_by_actual_tick_count():
    life = _Fixture([-2, 0, 1, -2])

    out = life.present(_core(), torch.zeros(1, 2), plastic_override=False,
                       stop_on_zonal_event=True)

    assert len(life.calls) == 2
    assert out.dwell_telemetry["planned_ticks"] == 4
    assert out.dwell_telemetry["actual_ticks"] == 2
    assert out.dwell_telemetry["first_valid_event_tick"] == 41
    assert out.dwell_telemetry["stopped_on_event"] is True
    assert torch.equal(out.combined_spikes, torch.full((1, 2), 1.5))
    assert torch.equal(out.combined_l5_drive, torch.full((1, 1), 3.0))
    assert torch.equal(out.combined_formal_l5_drive, torch.full((1, 1), 4.5))
    assert torch.allclose(out.gating_weights, torch.tensor([1.5, 3.0]))
    assert torch.equal(out.spike_count_window, torch.tensor([1.0, 2.0]))


def test_logical_token_event_is_only_sent_on_first_tick():
    life = _Fixture([-2, -2, 0, -2])

    life.present(_core(), torch.zeros(1, 2), plastic_override=False,
                 stop_on_zonal_event=True)

    assert [call["token_event"] for call in life.calls] == [True, False, False]


def test_exception_restores_prior_training_active_state():
    life = _Fixture([-2, -2, -2, -2], fail_at=1)

    with pytest.raises(RuntimeError, match="stub tick failure"):
        life.present(_core(), torch.zeros(1, 2), plastic_override=False,
                     stop_on_zonal_event=True)

    assert life.training_active is True


def test_first_event_mode_rejects_plasticity_and_refractory_retries():
    life = _Fixture([-2, 0, -2, -2])

    with pytest.raises(ValueError, match="nonplastic steps"):
        life.present(_core(), torch.zeros(1, 2), plastic_override=True,
                     stop_on_zonal_event=True)
    with pytest.raises(ValueError, match="nonplastic steps"):
        life.present(_core(), torch.zeros(1, 2), plastic_override=False,
                     dwell_refractory_continuation=True,
                     stop_on_zonal_event=True)

    assert life.calls == []
    assert life.training_active is True
