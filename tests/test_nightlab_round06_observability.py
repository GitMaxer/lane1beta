"""Actual native event and role-gate observability, never a G3 quality test."""
import pytest
import torch

from tools.probes.nightlab_round05_native_response import fixture
from tools.probes.nightlab_round06_observability import _arm, _role_arms, study
from ziwago.organism.trainer_handoff import data_sha256


@pytest.mark.parametrize('seed,capacitance',[(19,2.),(73,1.)])
def test_native_shared_input_mass_kernel_and_role_continuation(seed,capacitance):
    torch.set_num_threads(1)
    report=study(seed,capacitance)
    assert report['anchor_sha']==report['restored_sha']
    assert report['repeat_exact'] and report['actual_physical_ticks']==96
    assert report['roles']['agent_cleanup_exact']
    assert report['roles']['swapped_cleanup_exact']
    assert report['roles']['block_swap_code_distance']>1.
    for arm in report['arms'].values():
        for row in arm['rows']:
            assert row['shared_drive_exact'] and row['eventful']
            g=row['geometry']
            assert g['raw_oracle_error']<2e-5
            assert g['contrast_raw_norm']==g['contrast_normalized_norm']==0.
            assert g['contrast_rank']['rank']==0
            assert g['radial_error']<1e-10
            for fd in g['finite_difference_zone_swap']:
                assert fd['observed_direction_norm']<1e-12
            if row['role_oracle'] is not None:
                r=row['role_oracle']
                assert r['error']<2e-6 and r['binding_norm']>0.
                assert r['aggregate_conditional_rank']['rank']==r['support_nonzeros']-1
    base=report['arms']['none']['rows']
    assert base[0]['geometry']['fresh_normalized_rank']['rank']==0
    assert base[1]['geometry']['fresh_normalized_rank']['rank']>=1
    comparisons={(x['left'],x['right']):x['rows'] for x in report['comparisons']}
    onset,continuation=comparisons['agent','swapped_agent']
    assert onset['physical_equal'] and onset['block_distances'][2]>1.
    assert onset['score_distance']>.1
    assert continuation['physical_equal'] and continuation['exact_score_equal']
    assert continuation['exact_feature_equal']
    assert all(r['physical_equal'] and r['exact_feature_equal'] and r['exact_score_equal']
               for r in comparisons['agent','block_swap'])
    assert all(r['physical_equal'] and r['score_distance']>.1
               for r in comparisons['agent_persistent','swapped_persistent'])
    changed=comparisons['none','changed_input']
    assert all(not r['physical_equal'] and r['score_distance']>.01 for r in changed)
    assert not report['release_permitted'] and not report['trainer_or_architecture_change']


def test_real_silent_mesh_cannot_be_authorized_by_external_role_trace():
    torch.set_num_threads(1)
    core=fixture(19,capacitance=1e6,ff_strength=0.,dwell=6)
    anchor=core.export_runtime_state()
    roles,_=_role_arms(19)
    a=_arm(core,anchor,None)
    b=_arm(core,anchor,roles['agent'])
    for r,s in zip(a['rows'],b['rows'],strict=True):
        assert not r['eventful'] and not s['eventful']
        assert r['physical_sha']==s['physical_sha']
        assert torch.count_nonzero(s['feature'])==0 and torch.count_nonzero(s['score'])==0
        assert torch.equal(r['feature'],s['feature']) and torch.equal(r['score'],s['score'])
    assert data_sha256(core.export_runtime_state())==data_sha256(anchor)


def test_real_vsa_cleanup_distinct_fillers_small_complete_permutation_oracle():
    from tools.probes.nightlab_round06_observability import role_cleanup_study
    torch.set_num_threads(1)
    result=role_cleanup_study(19)
    assert result['cases']==result['exact']==768
    assert result['minimum_margin']>=52.
    assert all(r['nonpositive_margin']==0 for r in result['by_role'].values())
