"""Actual Mesh writer regressions: no phantom normalization learning."""
import pytest
import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh


DEVICES=["cpu"]+["cuda"] if torch.cuda.is_available() else ["cpu"]


def setup(device):
    m=CorticalSynapticMesh(1,8,seed=97,connections_per_source=2,learning_rate=1.0)
    if device!="cpu":
        for name in ("zone_targets","zone_connection_weights","eligibility",
                     "recurrent_targets","recurrent_connection_weights","recurrent_eligibility"):
            setattr(m,name,getattr(m,name).to(device))
    rows=torch.tensor([[.5000000596046448,.5000000596046448], # valid rounded sum >1
                       [.5000000596046448,.5000000596046448], # reject support prune
                       [.375,.625],                            # real accepted update
                       [.25,.25],                              # grossly invalid sum .5
                       [0.,1.],                                # existing sparse support
                       [0.,0.],                                # vacant row
                       [.4999999403953552,.4999999403953552], # valid rounded sum <1
                       [.4,.6]],device=device)
    m.zone_connection_weights[0].copy_(rows)
    m.recurrent_connection_weights.copy_(rows)
    # Use one target per coordinate; credit=1 means eligibility intentionally
    # supplies the signed arithmetic fixture, not a physical trace example.
    m.zone_targets.zero_();m.recurrent_targets.zero_()
    return m,rows


def exact_stock_accepted(w,d):
    p=(w+d).clamp(0,1);s=p.sum()
    return p/s.clamp_min(1e-8) if s>1e-8 else p


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("timed",[False,True])
def test_actual_mesh_mixed_represented_noop_and_accepted_rows(device,timed):
    m,b=setup(device)
    epsilon=2.**-31
    d=torch.tensor([[epsilon,-epsilon],[-1.,epsilon],[.1,-.05],[0.,0.],
                    [.1,0.],[.1,.1],[-epsilon,epsilon],[0.,0.]],device=device)
    if timed:
        # Explicit real API path with one clocked chemistry sample.
        m.learn(torch.ones((1,8),device=device),eligibility_by_tick=(d.unsqueeze(0),),
                recurrent_eligibility_by_tick=(d,),
                temporal_credit_denominator=1,
                recurrent_plasticity_gain_by_tick=(1.,),dopamine=.5)
    else:
        m.eligibility[0].copy_(d);m.recurrent_eligibility.copy_(d)
        m.learn(torch.ones(8,device=device),dopamine=.5)
    expected=b.clone()
    expected[2]=exact_stock_accepted(b[2],d[2])
    expected[3]=exact_stock_accepted(b[3],d[3])  # explicit preexisting gross row repair
    # Signed-zero-safe bit identity; valid rounded and rejected rows untouched.
    assert torch.equal(m.zone_connection_weights[0].view(torch.int32),expected.view(torch.int32))
    assert torch.equal(m.recurrent_connection_weights.view(torch.int32),expected.view(torch.int32))
    assert torch.equal(m.zone_connection_weights[0]>0,b>0)
    assert torch.equal(m.recurrent_connection_weights>0,b>0)
    expected_norm=float(torch.sqrt(2*(expected-b).square().sum()))
    assert m.last_update_norm==expected_norm
    assert m.zone_connection_weights.dtype==torch.float32


@pytest.mark.parametrize("device",DEVICES)
def test_noop_repeated_valid_off_ulp_rows_never_drift_or_telemetry(device):
    m,b=setup(device)
    # Remove explicit invalid row from this true no-op-only fixture.
    b[3]=torch.tensor([.5,.5],device=device)
    m.zone_connection_weights[0].copy_(b);m.recurrent_connection_weights.copy_(b)
    m.eligibility.fill_(2.**-31);m.recurrent_eligibility.fill_(2.**-31)
    for _ in range(20):
        norm=m.learn(torch.ones(8,device=device),dopamine=.5)
        assert norm==0. and m.last_update_norm==0.
    assert torch.equal(m.zone_connection_weights[0].view(torch.int32),b.view(torch.int32))
    assert torch.equal(m.recurrent_connection_weights.view(torch.int32),b.view(torch.int32))


@pytest.mark.parametrize("device",DEVICES)
def test_support_rejection_priority_leaves_invalid_before_unchanged(device):
    m,b=setup(device)
    # Explicit invalid row that would also lose its positive contact;
    # rejecting structural mutation takes priority over legacy sum repair.
    b[1]=torch.tensor([.2,.3],device=device)
    m.zone_connection_weights[0].copy_(b);m.recurrent_connection_weights.copy_(b)
    m.eligibility.zero_();m.recurrent_eligibility.zero_()
    m.eligibility[0,1,0]=-1.;m.recurrent_eligibility[1,0]=-1.
    m.learn(torch.ones(8,device=device),dopamine=.5)
    assert torch.equal(m.zone_connection_weights[0,1].view(torch.int32),b[1].view(torch.int32))
    assert torch.equal(m.recurrent_connection_weights[1].view(torch.int32),b[1].view(torch.int32))
