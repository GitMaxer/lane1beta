from dataclasses import replace
import pytest
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.position_budget import PLANS, allocate, acquire
from ziwago.research.active_coverage import input_options
from ziwago.research.scope_coverage import expanded_panel
from ziwago.research.scope_inventory import FAMILIAR
from ziwago.research.reuse_prefill import capture_reused_sequence
from tools.probes.deep_research_v_native_continual import make_core, cases_for


def test_exact_nested_allocation_is_label_free_and_equal_debit():
    _, _, _, g = expanded_panel(163); cases = g['train1', *FAMILIAR]
    options = input_options(cases)
    changed = [replace(c, sequence=replace(c.sequence, target_ids=(1,2,31))) for c in cases]
    assert input_options(changed) == options
    last = set()
    for arm, (n, full, _) in PLANS.items():
        plan, report = allocate(options, arm=arm, seed=163, stage=1)
        assert len(plan) == n and sum(p==3 for _,p in plan) == full
        assert report['planned_ticks'] == (968 if arm=='full88' else 616)
        assert last <= {k for k,_ in plan}; last = {k for k,_ in plan}
        assert allocate(input_options(changed), arm=arm, seed=163, stage=1)[0] == plan
    with pytest.raises(ValueError): allocate(options[:-1], arm='broad86', seed=163, stage=1)


def test_real_prefix_observations_are_not_imputed_and_match_full():
    core = make_core(167); case = cases_for(167)['old']['train'][0]
    before = data_sha256(core.export_runtime_state())
    full, a = capture_reused_sequence(core, case)
    first, b = acquire(core, case, 1, query_preparation_mode='native')
    assert b['positions'] == a['positions'][:1]
    assert b['omitted_positions'] == [1,2] and b['cost']['physical_acquisition_ticks'] == 5
    assert first.observed_positions == 1 and first.physical_ticks == 3
    assert torch.equal(first.features,full.features[:1]) and torch.equal(first.targets,full.targets[:1])
    assert core.eos_token_id not in first.targets.tolist()
    with pytest.raises(ValueError): capture_reused_sequence(core, case, max_positions=0)
    with pytest.raises(ValueError): capture_reused_sequence(core, case, max_positions=4)
    with pytest.raises(ValueError): acquire(core, case, 1, legacy=True, query_preparation_mode='native')
    assert data_sha256(core.export_runtime_state()) == before


def test_prefix_eventless_is_censored_still_charged():
    core = make_core(173); case = cases_for(173)['old']['train'][0]
    for col in core.moe_cortex.columns:
        col.pyr.theta.fill_(10000.); col.pyr.theta_base.fill_(10000.)
    first, r = acquire(core, case, 1, query_preparation_mode='native')
    assert first.observed_positions == first.eventless_positions == 1
    assert first.features.shape == (0,516) and first.targets.numel()==0
    assert r['cost']['physical_acquisition_ticks'] == 5
    assert r['omitted_positions'] == [1,2]
