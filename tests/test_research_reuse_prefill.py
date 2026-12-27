"""V.14 acquisition parity at the real first decoder boundary."""
from dataclasses import replace
import pytest
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.reuse_prefill import compare_capture_paths, capture_reused_sequence
from tools.probes.deep_research_v_native_continual import make_core, cases_for


def test_exact_reuse_real_trajectory_and_debit():
    core = make_core(137)
    case = cases_for(137)['old']['train'][0]
    before = data_sha256(core.export_runtime_state())
    base, reused, row = compare_capture_paths(core, case)
    assert torch.equal(base.features, reused.features) and torch.equal(base.targets, reused.targets)
    assert row['exact_trajectory'] and row['exact_training_capture']
    assert row['baseline_cost']['physical_acquisition_ticks'] == 14
    assert row['cost']['physical_acquisition_ticks'] == 11
    assert row['cost']['reused_ticks'] == 3 and reused.physical_ticks == 9
    assert [r['prefix'] for r in row['positions']] == [[], [17], [17, 18]]
    assert data_sha256(core.export_runtime_state()) == before
    assert '_language_token_distribution' not in vars(core)
    assert 'pure_neural_generate_response' not in vars(core)


def test_first_distribution_is_target_free_even_with_different_teacher_continuation():
    core = make_core(139)
    case = cases_for(139)['old']['train'][0]
    a, r = capture_reused_sequence(core, case)
    b, s = capture_reused_sequence(core, replace(case, target_ids=(20, 19, 31)))
    assert a.prefill_sha256 == b.prefill_sha256
    assert r['positions'][0] == s['positions'][0]
    assert s['positions'][1]['prefix'] == [20]
    assert r['positions'][1]['prefix'] == [17]
    assert b.targets.tolist() == [20, 19, 31]
    with pytest.raises(ValueError, match='split'):
        capture_reused_sequence(core, replace(case, split='old_holdout'))


def test_restore_and_rng_with_stochastic_neurons_and_failure(monkeypatch):
    core = make_core(149)
    for col in core.moe_cortex.columns:
        col.pyr.cfg.stochastic = True
    case = cases_for(149)['old']['train'][0]
    before = data_sha256(core.export_runtime_state())
    _, _, report = compare_capture_paths(core, case)
    assert report['exact_trajectory'] and data_sha256(core.export_runtime_state()) == before
    original = core._language_token_distribution
    calls = []
    def fail(q, prefix, pos, **kwargs):
        calls.append(pos)
        if pos == 1:
            raise RuntimeError('injected continuation failure')
        return original(q, prefix, pos, **kwargs)
    monkeypatch.setattr(core, '_language_token_distribution', fail)
    with pytest.raises(RuntimeError, match='injected continuation failure'):
        capture_reused_sequence(core, case)
    assert calls == [0, 1]
    assert core._language_token_distribution is fail
    assert data_sha256(core.export_runtime_state()) == before


def test_scope_role_preparation_exact_boundary():
    from tools.probes.deep_research_v_scope import make_core as scope_core, configure, install
    from ziwago.research.scope_coverage import expanded_panel
    from ziwago.research.scope_inventory import FAMILIAR
    seed = 151
    ids, _, base, groups = expanded_panel(seed)
    core = scope_core(seed, ids)
    _, _, _, _, _, p = configure(core, ids, base, seed)
    install(core, p, 'informative')
    for example in groups['train1', *FAMILIAR][:4]:
        _, _, report = compare_capture_paths(core, example.sequence, query_preparation_mode='scope_gate')
        assert report['exact_trajectory']


def test_eventless_rows_are_censored_and_still_charged():
    core = make_core(157)
    for col in core.moe_cortex.columns:
        col.pyr.theta.fill_(10000.)
        col.pyr.theta_base.fill_(10000.)
    before = data_sha256(core.export_runtime_state())
    a, b, r = compare_capture_paths(core, cases_for(157)['old']['train'][0])
    assert a.eventless_positions == b.eventless_positions == 3
    assert b.features.shape == (0, 516) and b.targets.numel() == 0
    assert all(not x['eventful'] for x in r['positions'])
    assert r['cost']['physical_acquisition_ticks'] == 11
    assert data_sha256(core.export_runtime_state()) == before
