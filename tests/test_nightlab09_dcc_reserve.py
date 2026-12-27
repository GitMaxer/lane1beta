import pytest
from tools.probes.nightlab_round09_dcc_reserve import study, explicit_reopen

@pytest.mark.parametrize('seed',[19,73])
def test_legacy_readout_nominal_open_reserve_is_not_effective_update(seed):
    r=study(seed);assert r['anchor']==r['restored'];assert 300<r['first_zero_eta_step']<400
    a=r['arms'];assert a['ordinary']['available_tiles']==4
    assert a['ordinary']['weight_delta_nnz']==a['reopen_all']['weight_delta_nnz']==0
    assert a['ordinary']['reported_token_updates']==a['reopen_all']['reported_token_updates']==1
    assert a['dcc_off_control']['weight_delta_nnz']>0 and a['ordinary']['p_target_before']<1.

def test_dcc_reopen_removes_closure_not_elapsed_maturity():
    r=explicit_reopen();assert sum(r['before']['closed'])==3 and sum(r['after']['closed'])==0
    assert r['before']['eta']==r['after']['eta']==[0.]*4
