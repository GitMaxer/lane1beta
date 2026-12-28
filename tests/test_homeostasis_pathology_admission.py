"""Atomic scalar pathology admission on actual physical column owners."""
import pytest
import torch

from test_homeostasis_review_regressions import _column
from test_organism_load import state_fingerprint
from ziwago.config import HomeostasisCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.homeostasis.controller import HomeostaticController


def _receipt(controller, columns):
    return state_fingerprint(export_runtime_tree([controller, *columns]))


def _owners(columns):
    return [(w.u_syn, w.u_syn._version, w.w_slow, w.w_slow._version)
            for col in columns for w in (col.w_ff, col.w_fb, col.w_rec)]


@pytest.mark.parametrize('name,bad', [('w_explode', float('nan')), ('w_explode', 0.),
                                      ('w_collapse', float('inf')), ('w_collapse', -1.)])
def test_due_late_zone_refuses_invalid_pathology_before_any_owner_write(name, bad):
    controller = HomeostaticController(HomeostasisCfg(wnorm_every=1))
    columns = [_column('SENS'), _column('PFC')]
    setattr(columns[1].pathology_cfg, name, bad)
    before = _receipt(controller, columns)
    refs = _owners(columns)
    with pytest.raises(ValueError, match=name.removeprefix('w_')):
        controller.regulate(columns, sigma=1.5, dt_ms=32.)
    assert _receipt(controller, columns) == before
    for (u, uv, w, wv), (u2, uv2, w2, wv2) in zip(refs, _owners(columns)):
        assert u is u2 and w is w2 and uv == uv2 and wv == wv2
    assert controller._tick == 0
    assert not hasattr(controller, '_wnorm_elapsed_ms')
    # Repair and actually consume this due scaling opportunity once.
    setattr(columns[1].pathology_cfg, name, 1e3 if name == 'w_explode' else 1e-6)
    report = controller.regulate(columns, sigma=1.5, dt_ms=32.)
    assert controller._tick == 1
    assert report['synaptic_scaling']['due']
    assert report['synaptic_scaling']['status'] == 'applied'


@pytest.mark.parametrize('mode', ['not_due', 'weight_updates_disabled', 'all_synapses_disabled'])
def test_bad_pathology_threshold_not_consumed_when_no_eligible_scaling_writer(mode):
    controller = HomeostaticController(HomeostasisCfg(wnorm_every=2 if mode == 'not_due' else 1))
    columns = [_column('SENS'), _column('PFC')]
    columns[1].pathology_cfg.w_explode = float('nan')
    if mode == 'all_synapses_disabled':
        for w in (columns[1].w_ff, columns[1].w_fb, columns[1].w_rec):
            w.learning_enabled = False
    report = controller.regulate(columns, sigma=1.5, dt_ms=32.,
                                 allow_weight_updates=mode != 'weight_updates_disabled')
    assert controller._tick == 1
    assert report['synaptic_scaling']['status'] == {
        'not_due':'not_due', 'weight_updates_disabled':'blocked_weight_updates_disabled',
        'all_synapses_disabled':'applied',
    }[mode]
