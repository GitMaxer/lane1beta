"""The active physiological experiment must never leak to learning, onset or peers."""
from types import SimpleNamespace
import pytest
import torch

from ziwago.cortex.afferent_delivery import (
    current_delivery, delivery_experiment, recovery_window, route,
)
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Organism


def test_experiment_unwinds_exception_identity_and_rejects_learning():
    owner = object()
    with pytest.raises(RuntimeError, match="deliberate"):
        with delivery_experiment(owner, "compete") as log:
            assert current_delivery() is None
            with pytest.raises(ValueError):
                with delivery_experiment(owner, "observe"):
                    pass
            with recovery_window(owner, 0, False):
                assert current_delivery() is None
            with recovery_window(object(), 1, False):
                assert current_delivery() is None
            with pytest.raises(ValueError):
                with recovery_window(owner, 1, True):
                    pass
            with recovery_window(owner, 1, False):
                assert current_delivery() == (owner, "compete", log, False)
                raise RuntimeError("deliberate")
    assert current_delivery() is None
    with recovery_window(owner, 1, False):
        assert current_delivery() is None


def test_real_window_activates_only_on_continuation_without_repeat_onset():
    calls = []
    def present(core, x, **options):
        mode = current_delivery()
        calls.append((options["token_event_at_start"], None if mode is None else mode[1]))
        frame = SimpleNamespace(mesh_activity=x, win=torch.tensor([len(calls) == 2]))
        return SimpleNamespace(zone_event_frames=(frame,), spike_count_window=x,
                               dwell_telemetry={})
    life = SimpleNamespace(cfg=SimpleNamespace(language_full_window=True, ticks_per_token=1),
                           present=present)
    loop = SimpleNamespace(stop_on_zonal_event=True,
                           _final_zonal_source_mask=lambda frame: frame.win)
    core = SimpleNamespace(_require_life=lambda: life, spiking_language_loop=loop,
                           chemistry=SimpleNamespace(phase="awake"))
    with delivery_experiment(core, "compete"):
        out = Organism._present_language_window(core, torch.ones((1, 2)), concepts=None,
                  cortical_learning=False, hippocampal_learning=False,
                  dwell_value_signal=0, min_dwell=1, extra_windows=2)
    assert calls == [(True, None), (False, "compete")]
    assert out.dwell_telemetry["recovery_total_ticks"] == 2
    assert len(out.zone_event_frames) == 2


def test_signed_recurrence_cannot_be_used_as_extra_budget():
    pool = SimpleNamespace(enable_elif_metabolic_gate=True,
                           down_phase_mask=torch.tensor([[True, True, True, False]]),
                           energy=torch.ones(1, 4), refr=torch.zeros(1, 4),
                           theta_up_atp=0.72, wake_cue_threshold=0.25)
    col = SimpleNamespace(pyr=pool, layer_slices={"all": slice(0, 4)})
    core = SimpleNamespace(moe_cortex=SimpleNamespace(columns=[col], global_clock_tick=45))
    ff = torch.tensor([[0.10, 0.21, 0.05, 0.02]])
    basal = torch.tensor([[-0.05, 0.20, 0.02, 0.04]])
    with delivery_experiment(core, "available") as log, recovery_window(core, 1, False):
        with pytest.raises(RuntimeError):
            route(col, current_delivery(), ff, basal, torch.zeros_like(ff), True)
        after, delta, old, sample = route(col, current_delivery(), ff, basal,
                                          torch.zeros_like(ff), False)
        assert torch.equal(old, pool.down_phase_mask)
        assert log == [sample]
        assert sample["before"] == pytest.approx(0.24)
        assert sample["moved"] == pytest.approx(0.22)
        assert sample["after_basal"] == pytest.approx(sample["before_basal"])
        torch.testing.assert_close(after, torch.tensor([[-0.05, 0.0, 0.0, 0.26]]))
        torch.testing.assert_close(delta, after - basal)


@pytest.mark.parametrize("mode,last,active", [
    ("arbor", False, True), ("last-arbor", False, False),
    ("last-arbor", True, True), ("compete", True, False),
])
def test_basal_tree_is_available_only_in_specified_recovery_window(mode, last, active):
    pool = SimpleNamespace(enable_elif_metabolic_gate=True,
                           down_phase_mask=torch.ones(1, 3, dtype=torch.bool),
                           energy=torch.ones(1, 3), refr=torch.zeros(1, 3),
                           theta_up_atp=0.72, wake_cue_threshold=0.25)
    col = SimpleNamespace(pyr=pool, layer_slices={"all": slice(0, 3)})
    core = SimpleNamespace(moe_cortex=SimpleNamespace(columns=[col], global_clock_tick=45))
    tree = torch.tensor([[0.10, 0.20, 0.0]])
    zero = torch.zeros_like(tree)
    with delivery_experiment(core, mode), recovery_window(core, 1, False, last=last):
        y, _, _, sample = route(col, current_delivery(), zero, tree, zero, False, tree=tree)
        expected = torch.tensor([[0.06, 0.24, 0.]]) if active else tree
        torch.testing.assert_close(y, expected)
        assert sample["after_basal"] == pytest.approx(sample["before_basal"])
