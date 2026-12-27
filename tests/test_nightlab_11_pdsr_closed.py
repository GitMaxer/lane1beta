"""Offline gate diagnostic; models the current actual native path, not a patch."""
import pytest
import torch

from tools.probes.nightlab_round11_pdsr_closed import witness, signed_gate, parity


@pytest.mark.parametrize('telemetry',[False,True])
def test_closed_sample_can_emit_nan_from_finite_input_and_weight(telemetry):
    r=witness(telemetry,'overflow')['results']
    assert r['legacy']['nonfinite_closed']==4
    assert r['legacy']['nonfinite_open']==0
    assert r['signed']['nonfinite_closed']==0
    assert r['signed']['open_digest']==r['legacy']['open_digest']
    assert r['signed']['gate_digest']==r['legacy']['gate_digest']


@pytest.mark.parametrize('telemetry',[False,True])
def test_global_closed_union_compaction_is_not_equivalent(telemetry):
    r=witness(telemetry,'global_closed')['results']
    assert r['legacy']['nonfinite_closed']==(0 if telemetry else 4)
    assert r['signed']['nonfinite_closed']==0
    assert r['signed']['open_digest']==r['legacy']['open_digest']


@pytest.mark.parametrize('telemetry',[False,True])
def test_plain_selection_erases_ordinary_signed_zero_but_signed_selection_preserves(telemetry):
    r=witness(telemetry,'finite')['results']
    assert r['legacy']['negative_closed_zeros']==4
    assert r['plain']['negative_closed_zeros']==0
    assert r['signed']['output_bits']==r['legacy']['output_bits']
    assert r['signed']['state_digest']==r['legacy']['state_digest']


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64])
def test_pointwise_selection_keeps_exact_finite_and_open_exceptional_bits(dtype):
    x=torch.tensor([0.,-0.,1.,-1.,float('inf'),float('-inf'),float('nan')],dtype=dtype)
    g=torch.tensor([False,False,True,False,True,False,False])
    bits={torch.float16:torch.int16,torch.bfloat16:torch.int16,
          torch.float32:torch.int32,torch.float64:torch.int64}[dtype]
    out=signed_gate(x,g)
    base=x*g.to(dtype)
    ordinary=torch.isfinite(x)
    assert torch.equal(out[ordinary].view(bits),base[ordinary].view(bits))
    assert torch.equal(out[g].view(bits),x[g].view(bits))
    assert torch.isfinite(out[~g]).all()


def test_actual_native_ordinary_state_and_output_exact():
    p=parity(11)
    assert p['equal'] and p['matches']==12
