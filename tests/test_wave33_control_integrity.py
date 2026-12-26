"""Wave33 control admission regression tests using real native control objects."""
import pytest
import torch

from ziwago.action.contextual import ContextualActionGate, ActionGateConfig
from ziwago.config import HomeostasisCfg
from ziwago.core.zone_identity import stable_zone_state_keys
from ziwago.homeostasis.controller import HomeostaticController
from test_homeostasis_review_regressions import _column
from test_wave31_control_integrity import digest


def test_zone_labels_cannot_steal_generated_keys():
    labels = ('x', 'x', 'zone:0:x', 'zone:0:x#1')
    keys = stable_zone_state_keys(labels)
    assert keys == ('zone:0:x#2', 'zone:1:x', 'zone:0:x', 'zone:0:x#1')
    assert stable_zone_state_keys(('y', 'x', 'x')) == ('y', 'zone:1:x', 'zone:2:x')
    cols = [_column(label) for label in labels]
    ctl = HomeostaticController(HomeostasisCfg(wnorm_every=0))
    ctl.monitor.push_local_columns(dict(zip(keys, (0.5, 1.5, 0.6, 1.6))))
    report = ctl.regulate(cols, sigma=1.0, dt_ms=32)
    assert len(ctl.zone_report) == 4
    assert [ctl.zone_report[k]['sigma_control'] for k in keys] == [0.5, 1.5, 0.6, 1.6]
    assert report['depression'] == 2 and report['potentiation'] == 2


def _gate():
    gate = ContextualActionGate(n_actions=2, context_dim=2,
                                cfg=ActionGateConfig(decision_threshold=0.00001))
    result = gate.step(torch.ones(2), torch.tensor([1., 0.]),
                       modulators={}, dt_ms=32, learn=True)
    assert result['new_commit']
    return gate, result['decision_id']


@pytest.mark.parametrize('field,value', [
    ('predicted_value', float('nan')), ('plasticity_scale', -1.0),
    ('features', torch.tensor([float('inf'), 0.])),
    ('action', -1), ('learnable', 1),
])
def test_bad_restored_action_ticket_rejected_without_consume(field, value):
    gate, decision = _gate()
    gate.pending[field] = value
    before = digest(gate)
    assert not gate.settle(decision + 1, 0.5)['consumed']
    with pytest.raises((TypeError, ValueError)):
        gate.settle(decision, 0.5)
    assert digest(gate) == before


def test_finite_overflowing_credit_rejected_without_consumption():
    gate, decision = _gate()
    gate.pending['predicted_value'] = -1.e308
    gate.pending['plasticity_scale'] = 4.
    before = digest(gate)
    with pytest.raises(ValueError, match='nonfinite'):
        gate.settle(decision, .5)
    assert digest(gate) == before


@pytest.mark.parametrize('bad', [
    'zero_reference_dt', 'reverse_depression', 'bad_timer', 'bad_measurement',
    'bad_control', 'duplicate_column', 'elapsed_overflow',
])
def test_homeostasis_rejects_bad_admission_without_writes(bad):
    ctl = HomeostaticController(HomeostasisCfg(wnorm_every=2))
    col = _column('A')
    cols, dt = [col], 32.0
    if bad == 'zero_reference_dt':
        ctl.cfg.regulation_reference_dt_ms = 0.0
    elif bad == 'reverse_depression':
        ctl.cfg.u_syn_depression_factor = 1.1
    elif bad == 'bad_timer':
        ctl._wnorm_elapsed_ms = float('nan')
    elif bad == 'bad_measurement':
        ctl.monitor.push_local_columns({'A': 1.0})
        ctl.monitor.zone_sigmas['A'] = float('nan')
    elif bad == 'bad_control':
        ctl.zone_effective_sigma['A'] = float('nan')
    elif bad == 'duplicate_column':
        cols.append(col)
    elif bad == 'elapsed_overflow':
        dt = 1e308
    before = digest(ctl), digest(col)
    with pytest.raises(ValueError):
        ctl.regulate(cols, sigma=1.5, dt_ms=dt)
    assert (digest(ctl), digest(col)) == before


def test_limbic_finite_overflowed_norm_preserves_conditioning_and_monotony():
    from ziwago.emotion.limbic import LimbicSystem
    small = LimbicSystem(4, 3, n_bla=4, seed=9)
    large = LimbicSystem(4, 3, n_bla=4, seed=9)
    xt = torch.tensor([1., 0., 0., 0.])
    sp = torch.tensor([1., 0., 0.])
    giant = torch.finfo(torch.float32).max
    args = dict(free_energy=.25, intrinsic_rpe=.5, atp_mean=.85, ext_reward=.2)
    for _ in range(2):
        result = small.step(xt, sp, **args)
        scaled_result = large.step(xt * giant, sp * giant, **args)
        assert result == scaled_result
    for name in ('w_low_pos', 'w_low_neg', 'w_high_pos', 'r_pos', 'r_neg'):
        assert torch.equal(getattr(small, name), getattr(large, name))
    assert large.monotony_ema == small.monotony_ema > 0.
