"""Round05: actual native sparse transpose and same-anchor finite-response witness."""
import numpy as np
import pytest
import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh, export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.nightlab_round05_native_response import study


@pytest.mark.parametrize('bad',[False,True,.9,np.float64(1.),'1',torch.tensor([1]),torch.tensor(1.5)])
def test_feedback_zone_address_is_integral_scalar_before_cast(bad):
    m=CorticalSynapticMesh(2,8,seed=19)
    before=data_sha256(export_runtime_tree(m))
    with pytest.raises(ValueError,match='zone_id.*integer'):
        m.project_population_credit_to_zone(torch.arange(8.),bad)
    assert data_sha256(export_runtime_tree(m))==before
    expected=m.project_population_credit_to_zone(torch.arange(8.),1)
    assert torch.equal(m.project_population_credit_to_zone(torch.arange(8.),np.int64(1)),expected)
    assert torch.equal(m.project_population_credit_to_zone(torch.arange(8.),torch.tensor(1)),expected)


@pytest.mark.parametrize('bad',['fractional_targets','integer_valued_float_targets','int32_targets','complex_weights','complex_credit','quantized_weights','quantized_credit'])
def test_credit_projection_rejects_malformed_receipt_before_lossy_cast(bad):
    m=CorticalSynapticMesh(2,8,seed=19)
    credit=torch.arange(8.)
    if bad=='fractional_targets':
        m.zone_targets=m.zone_targets.float()
        m.zone_targets[0,0,0]=1.75
    elif bad=='integer_valued_float_targets': m.zone_targets=m.zone_targets.float()
    elif bad=='int32_targets': m.zone_targets=m.zone_targets.int()
    elif bad=='complex_weights': m.zone_connection_weights=m.zone_connection_weights.to(torch.complex64)+.5j
    elif bad=='complex_credit': credit=credit.to(torch.complex64)+.5j
    elif bad=='quantized_weights': m.zone_connection_weights=torch.quantize_per_tensor(m.zone_connection_weights,.1,0,torch.qint8)
    elif bad=='quantized_credit': credit=torch.quantize_per_tensor(credit,.1,0,torch.qint8)
    # The projector is read-only even for malformed evidence. Tensor clones
    # also cover invalid complex maps without depending on export dtype support.
    a,b=m.zone_targets.clone(),m.zone_connection_weights.clone()
    with pytest.raises(ValueError,match='real|integer'):
        m.project_population_credit_to_zone(credit,0)
    assert torch.equal(a,m.zone_targets) and torch.equal(b,m.zone_connection_weights)


@pytest.mark.parametrize('z',[0,1])
@pytest.mark.parametrize('batch',[1,3])
def test_actual_native_mesh_forward_transpose_duality_with_duplicate_targets(z,batch):
    m=CorticalSynapticMesh(2,8,seed=19,connections_per_source=2)
    g=torch.Generator().manual_seed(73)
    # Duplicate sparse targets are genuine distinct edge contributions.
    m.zone_targets[z,:,1]=m.zone_targets[z,:,0]
    m.zone_connection_weights.copy_(torch.rand(m.zone_connection_weights.shape,generator=g)*.2)
    x=torch.rand(batch,8,generator=g)*.2
    c=torch.randn(batch,8,generator=g)
    events=torch.zeros(2,batch,8);events[z]=x
    gate=torch.zeros(2);gate[z]=1.
    real=m.integrate(events,gate,None,tick_id=1)
    # Exact geometry audit in float64 against independently accumulated dense W.
    T=torch.zeros(8,8,dtype=torch.float64)
    for src in range(8):
        for k in range(2):
            dst=int(m.zone_targets[z,src,k]);T[dst,src]+=float(m.zone_connection_weights[z,src,k])
    reference=x.double()@T.t()
    torch.testing.assert_close(real.activity.double(),reference,rtol=1e-6,atol=1e-8)
    before=data_sha256(export_runtime_tree(m))
    dx=m.project_population_credit_to_zone(c,np.int64(z))
    torch.testing.assert_close(dx.double(),c.double()@T,rtol=1e-6,atol=1e-8)
    torch.testing.assert_close((real.activity.double()*c.double()).sum(),(x.double()*dx.double()).sum(),rtol=1e-6,atol=1e-8)
    assert data_sha256(export_runtime_tree(m))==before


def test_native_finite_response_probe_same_anchor_common_input_and_dormant_control():
    torch.set_num_threads(1)
    out=study(19,capacitance=.1,ff_strength=2.,dwell=3,windows=1,h=.5,
              directions=('mesh0','dormant_mesh2','mesh0_redistribute'))
    assert out['anchor_sha']==out['restored_sha'] and out['observer_identity']
    baseline=out['baseline']['rows'][0]
    assert baseline['eventful'] and all(x>0 for x in baseline['fresh_by_zone'][:2])
    changed=out['directions']['mesh0']['arms']['-0.5']['rows'][0]
    assert changed['final_source_changes']>0 and changed['native_score_delta_l2']>1e-3
    assert changed['prefix384_max_abs_delta']<1e-6 and changed['spike_cell_changes']==0
    assert changed['common_drive_max_abs_delta']==0.
    dormant=out['directions']['dormant_mesh2']['arms']['0.5']['rows'][0]
    assert dormant['final_source_changes']==dormant['spike_cell_changes']==0
    assert dormant['native_score_delta_l2']==dormant['mesh_delta_l2']==0.
    redistributed=out['directions']['mesh0_redistribute']['arms']
    for arm in redistributed.values():
        assert arm['weight_diagnostics'][0]['positive_support_unchanged']
        assert arm['weight_diagnostics'][0]['max_row_sum_delta']==0.
    assert any(arm['rows'][0]['native_score_delta_l2']>1e-3 for arm in redistributed.values())
    assert not out['derivative_claimed'] and not out['release_permitted']


def test_real_boolean_and_integer_credit_weight_materialization_stays_compatible():
    m=CorticalSynapticMesh(2,8,seed=19)
    m.zone_connection_weights=torch.ones_like(m.zone_connection_weights,dtype=torch.bool)
    credit=(torch.arange(8)%2)==0
    actual=m.project_population_credit_to_zone(credit,0)
    expected=(credit.float()[m.zone_targets[0]]*m.zone_connection_weights[0].float()).sum(dim=-1)
    assert torch.equal(actual,expected)
    m.zone_connection_weights=m.zone_connection_weights.long()
    assert torch.equal(m.project_population_credit_to_zone(credit.long(),0),expected)
