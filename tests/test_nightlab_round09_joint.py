"""Native local readout DCC/ACL factorial; not physical Mesh training."""
import pytest
import torch

from tools.probes.nightlab_round09_joint import _theoretical, study


def test_native_local_dcc_acl_factorial_with_actual_protected_probes():
    torch.set_num_threads(1)
    r=study()
    assert r['anchor_sha']==r['restored_sha']
    assert r['physical_ticks']==0 and r['local_update_calls']==51
    assert r['plateau']['l2']==pytest.approx(1.,abs=1e-6)
    assert r['plateau']['active_rows']==31 and r['plateau']['quiet_active_rows']==0
    assert r['first_product_oracle']['row_gain_exact']
    assert r['first_product_oracle']['materialized_weight_product_error']<2e-6
    first=r['factorial']['first']['norms'];total=r['factorial']['total']['norms']
    assert 0<first['11']<first['01']<first['10']<first['00']
    assert 0<total['11']<total['01']<total['10']<total['00']
    assert r['factorial']['first']['interaction_l2']>.5
    initial=r['initial_old']['old_margin']
    assert r['arms']['00']['old']['old_margin']<r['arms']['10']['old']['old_margin']
    assert r['arms']['10']['old']['old_margin']<r['arms']['01']['old']['old_margin']
    assert r['arms']['11']['old']['old_margin']<initial
    assert r['arms']['11']['old']['old_margin']>r['arms']['01']['old']['old_margin']
    for name,a in r['arms'].items():
        assert len(a['steps'])==12
        assert all(x['stats']['readout_token_updates']==1 for x in a['steps'])
        assert all(x['stats']['bank_token_updates']==1 for x in a['steps'])
        assert all(x['receipt']['oracle_error']<2e-6 for x in a['steps'])
        assert all(x['weights_exact'] and x['controllers_exact']
                   for x in a['no_credit_pre']+a['no_credit_post'])
        ctl=a['steps'][-1]['controllers']
        if name[0]=='1':
            assert not any(ctl['dcc']['closed']) and not any(ctl['dcc']['consecutive'])
        if name[1]=='1':
            assert max(ctl['acl']['gate'])<.002473
    stress=r['retention_stress']['steps']
    assert stress[0]['controllers']['acl']['labels']==[0,2,2,2]
    assert stress[0]['actual']['changed_rows']==31 # HARD is not gain closure
    assert stress[1]['controllers']['dcc']['closed']==[False,True,True,True]
    assert stress[1]['actual']['changed_rows']==7
    assert all(i<16 for i in stress[1]['actual']['changed_row_ids'])
    dcc,acl=stress[1]['direct_retention_controls']
    assert dcc['actual_retention'] and dcc['blocked_closed']==[False]*4
    assert acl['actual_retention'] and acl['actual_labels']==[0,2,2,2]
    assert acl['blocked_labels']==[0,1,1,1]
    assert acl['actual_gate']==acl['blocked_gate']
    assert not r['release_permitted'] and not r['learning_law_changed']


def test_unit_l2_top32_plateau_default_readiness_upper_bound():
    a=_theoretical(16)
    assert a['max_gated_itpc']==pytest.approx(4/15)
    assert a['max_readiness']<.60
    assert a['max_acl_gate_from_zero']<.002473
    # Finite check backs the analytic piecewise monotonic envelope.
    values=[_theoretical(i)['max_gated_itpc'] for i in range(1,8193)]
    assert values.index(max(values))+1==20
    assert max(values)<.55
