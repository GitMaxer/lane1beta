"""Focused regressions for query poles and bounded cortical recovery."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14


def test_decoder_query_sums_individually_normalized_poles():
    q = torch.tensor([3.0, 0.0, 0.0])
    poles = [torch.tensor([0.0, 4.0, 0.0]), torch.tensor([0.0, 0.0, 2.0])]

    actual = ZiwagoPureSynapticDialogueOrganismV14._decoder_query(q, poles)

    expected = torch.tensor([0.0, 2 ** -0.5, 2 ** -0.5])
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("poles", [[], [torch.tensor([0.0, 2.0, 0.0])]])
def test_decoder_query_preserves_query_when_there_is_at_most_one_pole(poles):
    q = torch.tensor([3.0, 4.0, 0.0])

    actual = ZiwagoPureSynapticDialogueOrganismV14._decoder_query(q, poles)

    assert actual is q


@pytest.mark.parametrize("full_window", [False, True])
def test_language_window_preserves_onset_and_physical_event_frame(full_window):
    """The production window helper keeps onset and all recovery ticks aligned."""
    organism = object.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    silent_frame = SimpleNamespace(tick_id=11, mesh_activity="silent")
    retained_frame = SimpleNamespace(tick_id=12, mesh_activity="event")
    first = SimpleNamespace(zone_event_frames=(silent_frame,),
                            spike_count_window=torch.tensor([2.0]))
    recovery = SimpleNamespace(zone_event_frames=(retained_frame,),
                               spike_count_window=torch.tensor([3.0]))

    class Life:
        calls = []

        def present(self, core, x, **kwargs):
            self.calls.append(kwargs)
            return first if len(self.calls) == 1 else recovery

    life = Life()
    life.calls = []
    life.cfg = SimpleNamespace(ticks_per_token=1)
    if full_window:
        life.cfg.language_full_window = True
    organism.life = life
    organism.chemistry = SimpleNamespace(phase="awake")
    organism.spiking_language_loop = SimpleNamespace(
        _final_zonal_source_mask=lambda frame: torch.tensor([frame.tick_id == 12]))

    result = organism._present_language_window(
        torch.tensor([1.0]), concepts=["hello"], cortical_learning=False,
        hippocampal_learning=False, dwell_value_signal=0.0, min_dwell=1,
        extra_windows=1)

    assert len(life.calls) == 2
    assert life.calls[0].get("token_event_at_start", True) is True
    assert life.calls[1].get("token_event_at_start", False) is False
    if full_window:
        assert tuple(result.zone_event_frames) == (silent_frame, retained_frame)
        torch.testing.assert_close(result.spike_count_window, torch.tensor([2.0, 3.0]))
    else:
        assert tuple(result.zone_event_frames) == (retained_frame,)
        torch.testing.assert_close(result.spike_count_window, torch.tensor([3.0]))


def test_plastic_windows_keep_one_onset_and_physical_eligibility():
    org = object.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    calls = []

    def present(core, x, **opts):
        start = 2*len(calls)
        calls.append(opts)
        frames = tuple(SimpleNamespace(tick_id=i,mesh_activity=x,
                       mesh_zonal_eligibility=torch.tensor([i]),
                       mesh_recurrent_eligibility=torch.tensor([-i]))
                       for i in (start+1,start+2))
        return SimpleNamespace(zone_event_frames=frames,
                               spike_count_window=torch.zeros(2,1))

    org.life = SimpleNamespace(present=present,cfg=SimpleNamespace(
        language_full_window=True,ticks_per_token=2))
    org.chemistry = SimpleNamespace(phase="awake")
    org.spiking_language_loop = SimpleNamespace(stop_on_zonal_event=True,
        _final_zonal_source_mask=lambda f:torch.tensor([f.tick_id==3]))
    result = org._present_language_window(torch.ones(1),concepts=None,cortical_learning=True,
        hippocampal_learning=True,dwell_value_signal=0.,min_dwell=1,extra_windows=6)
    assert [c["token_event_at_start"] for c in calls]==[True,False]
    assert all(c["plastic_override"] and not c["dwell_refractory_continuation"]
               and not c.get("stop_on_zonal_event") and c["dwell_min_ticks"]==2 for c in calls)
    assert [f.mesh_zonal_eligibility.item() for f in result.zone_event_frames]==[1,2,3,4]
    assert [f.mesh_recurrent_eligibility.item() for f in result.zone_event_frames]==[-1,-2,-3,-4]
    assert result.dwell_telemetry["recovery_extra_windows_used"]==1


@pytest.mark.parametrize("value",[-1,True,17,1.5,1])
def test_recovery_requires_valid_budget_and_full_frames_before_training(value):
    org = object.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    org.life = SimpleNamespace(training_active=False,cfg=SimpleNamespace(language_full_window=False))
    with pytest.raises(ValueError):
        org.train_wave_with_neuromodulator_reward([],mesh_recovery_extra_windows=value)
    assert not org.life.training_active
