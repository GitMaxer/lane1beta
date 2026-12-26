import numpy as np
import pytest
from tools.probes.module_response_portfolio import response_portfolios,demo


def test_protected_synergy_can_break_greedy_single_slot_selection():
    r=demo();by={tuple(row['groups']):row for row in r['rows']}
    assert by[('cortex/0',)]['improvement_squared']==pytest.approx(0.)
    assert by[('mesh',)]['improvement_squared']==pytest.approx(0.)
    assert by[('decoder_sll',)]['improvement_squared']>0
    best=r['best_model_fit'];assert best['groups']==('cortex/0','mesh')
    assert best['residual']<1e-12 and best['protected_drift']<1e-12
    assert best['coefficients']==pytest.approx([.5,.5,0.])
    assert best['weighted_norm']==pytest.approx(2**-.5)
    assert best['validation_residual_observational']==pytest.approx(.15)
    assert not r['native_transfer_claimed']


def test_trust_budget_analytic_and_costs():
    r=response_portfolios([[3.,0.],[0.,1.]],np.empty((0,2)),[2.,1.],['a','b'],[4.,1.],budget=.5,max_groups=2)
    best=r['best_model_fit'];x=np.array(best['coefficients']);assert best['weighted_norm']==pytest.approx(.5)
    # Independently solve the scalar secular equation via KKT residual.
    lam=best['multiplier'];assert lam>0
    a=np.diag([3.,1.]);w=np.diag([4.,1.]);assert a.T@(a@x-np.array([2.,1.]))+lam*w@x==pytest.approx([0.,0.],abs=1e-10)


def test_rank_deficient_and_exact_protection_full_rank():
    r=response_portfolios([[1.,1.]],np.eye(2),[1.],['a','a'],[1.,1.],budget=2.,max_groups=1)
    assert r['best_model_fit']['null_dimension']==0 and r['best_model_fit']['residual']==1.
    r=response_portfolios([[1.,1.]],[[1.,1.],[2.,2.]],[1.],['a','a'],[1.,1.],budget=2.,max_groups=1)
    assert r['best_model_fit']['protected_rank']==1 and r['best_model_fit']['protected_drift']<1e-12
    assert r['best_model_fit']['residual']==pytest.approx(1.,abs=1e-10)


def test_validation_cannot_select_portfolio():
    common=dict(new_response=[[1.,.5]],protected_response=np.empty((0,2)),target=[1.],groups=['a','b'],costs=[1.,1.],budget=1.,max_groups=1)
    a=response_portfolios(**common,validation_response=[[0.,5.]],validation_target=[5.])
    b=response_portfolios(**common,validation_response=[[5.,0.]],validation_target=[5.])
    assert a['best_model_fit']['groups']==b['best_model_fit']['groups']==('a',)

@pytest.mark.parametrize('bad',[np.nan,np.inf,1e9])
def test_nonfinite_or_unscaled_matrix_rejected(bad):
    with pytest.raises(ValueError):response_portfolios([[bad]],[[0.]],[1.],['a'],[1.],budget=1.,max_groups=1)

def test_zero_budget_and_stale_group_reject():
    r=response_portfolios([[1.]],[[0.]],[1.],['a'],[1.],budget=0.,max_groups=1)
    assert r['best_model_fit']['coefficients']==[0.]
    with pytest.raises(ValueError):response_portfolios([[1.]],[[0.]],[1.],[],[1.],budget=1.,max_groups=1)


def test_ideal_dimension_differs_from_dense_or_eligible_coordinates():
    import torch
    from ziwago.organism.module_training_inventory import _ideal_dimension,_potential_shared_storage
    w=torch.zeros(3,4)
    mask=torch.tensor([[True,False,False,False],[True,True,True,False],[False,False,False,False]])
    assert _ideal_dimension(w,{'kind':'mesh_weight','support':mask})[0]==2  # 1+3 edges, 2 independent coords
    assert _ideal_dimension(w,{'kind':'projector'})[0]==8  # 4 unit columns on S², max stratum
    assert _ideal_dimension(w,{'kind':'cortical_slow','mutable':mask,'low':.1,'high':.1})[0]==0
    assert _ideal_dimension(w,{'kind':'cortical_slow','mutable':mask,'low':.1,'high':.9})[0]==4
    assert _potential_shared_storage({('a','x'):w[:1],('b','y'):w[1:]})==[['a/x','b/y']]
    assert _potential_shared_storage({('a','x'):w[:1].clone(),('b','y'):w[1:].clone()})==[]


from test_trace_first_trainer import tiny


def test_actual_native_inventory_is_read_only_and_bounds_ideal_geometry(tiny):
    from ziwago.organism.module_training_inventory import describe_training_inventory
    from ziwago.organism.native_slot_bundle import export_native_bundle
    core=tiny;before=export_native_bundle(core)['export_sha256']
    r=describe_training_inventory(core)
    assert r['ideal_geometry_not_effective_rank'] and not r['effective_degrees_of_freedom_measured']
    assert 0<r['ideal_constraint_dimension_sum']<=r['eligible_elements_upper_bound']<=r['dense_elements']
    assert r['potential_shared_storage_groups']==[]
    assert export_native_bundle(core)['export_sha256']==before


def test_protected_connected_signed_zero_is_not_a_legal_slot_mutation():
    import torch
    from ziwago.organism.trainer_handoff import _weights_valid,HandoffError,data_sha256
    base={'w':torch.tensor([[0.,.2]])};candidate={'w':torch.tensor([[-0.,.3]])}
    c={'w':{'kind':'cortical_slow','mask':torch.tensor([[True,True]]),
            'mutable':torch.tensor([[False,True]]),'low':0.,'high':1.}}
    assert torch.equal(base['w'][:,:1],candidate['w'][:,:1])
    assert data_sha256(base['w'][:,:1])!=data_sha256(candidate['w'][:,:1])
    with pytest.raises(HandoffError,match='protection'):_weights_valid(base,candidate,c)
    candidate['w'][0,0]=0.;_weights_valid(base,candidate,c)


def test_extreme_unscaled_tiny_budget_or_response_rejected_instead_of_false_certificate():
    p=np.empty((0,1))
    with pytest.raises(ValueError):response_portfolios([[1.]],p,[1e-200],['a'],[1.],budget=1e-300,max_groups=1)
    with pytest.raises(ValueError):response_portfolios([[1e-150]],p,[1e-150],['a'],[1.],budget=.5,max_groups=1)
    r=response_portfolios([[1e-10]],p,[1e-10],['a'],[1.],budget=.5,max_groups=1)
    assert r['best_model_fit']['coefficients'][0]==pytest.approx(.5)
    assert r['best_model_fit']['weighted_norm']<=.5*(1+1e-10)
    assert r['zero_baseline']['model_verified'] and r['zero_baseline']['weighted_norm']==0.
