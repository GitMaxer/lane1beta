"""Night Lab 04: finite temporal state must not fabricate or erase readouts."""
import pytest
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.laplace import LaplaceBank
from ziwago.memory.dual_hippocampus import MergedLaplaceBank,DualHippocampus
from test_wave30_physics_contracts import digest


def scaled_state(bank,dtype):
    m=torch.finfo(dtype).max
    bank.reset_state(1,dtype=dtype)
    t=torch.full_like(bank.state,m*.6);t[3]=m*.75
    return t


@pytest.mark.parametrize('cls',[LaplaceBank,MergedLaplaceBank])
@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64])
def test_finite_temporal_lateral_inhibition_and_means_survive_overflow(cls,dtype):
    b=cls(2,num_scales=8);b.state=scaled_state(b,dtype);before=digest(b)
    # Reference without potentially overflowing unscaled sum. Power-of-two
    # half-sums preserve large neighboring contributions.
    state=b.state
    exact=(state[3]-(state[2]*.5+state[4]*.5)).clamp_min(0.)
    out=b.time_cells()
    assert bool(torch.isfinite(out).all()) and float(out[3,0,0])>0
    torch.testing.assert_close(out[3],exact,rtol=0,atol=0)
    slow=b.slow_profile();assert torch.equal(slow,state[4])
    if cls is MergedLaplaceBank:
        m=state.abs().amax(0);ref=(state/m).mean(0)*m
        torch.testing.assert_close(b.context_summary(),ref,rtol=4*torch.finfo(dtype).eps,atol=0.)
    assert digest(b)==before


@pytest.mark.parametrize('cls',[LaplaceBank,MergedLaplaceBank])
def test_truly_unrepresentable_positive_timecell_is_rejected(cls):
    b=cls(2,num_scales=8);b.reset_state(1);m=torch.finfo(torch.float32).max
    b.state.fill_(-m*.8);b.state[3].fill_(m*.8);before=digest(b)
    with pytest.raises(ValueError,match='finite|representable'):
        b.time_cells()
    assert digest(b)==before


def core():
    return DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5)


def test_actual_native_tick_preserves_large_finite_temporal_readouts():
    d=core();t=scaled_state(d.laplace,torch.float32)
    d.laplace.state=t/d.laplace.alphas
    out=d.tick(torch.zeros(1,32),.8,.1,learn=False)
    assert d.tick_n==1 and bool(torch.isfinite(out.laplace_state).all())
    assert bool(torch.isfinite(out.slow_profile).all()) and bool(torch.isfinite(out.context_summary).all())
    assert float(out.time_cells[3,0,0])>0 and bool(torch.isfinite(out.time_cells).all())
    torch.testing.assert_close(out.time_cells[3],(out.laplace_state[3]-(out.laplace_state[2]*.5+out.laplace_state[4]*.5)).clamp_min(0.),rtol=0,atol=0)


def test_native_unrepresentable_timecell_rejected_before_both_clocks_and_memories():
    d=core();d.laplace.reset_state(1);m=torch.finfo(torch.float32).max
    target=torch.full_like(d.laplace.state,-m*.65);target[3].fill_(m*.65)
    d.laplace.state=target/d.laplace.alphas
    assert bool(torch.isfinite(d.laplace.state).all());before=digest(d)
    with pytest.raises(ValueError,match='finite|representable'):
        d.tick(torch.zeros(1,32),.8,.1,learn=False)
    assert digest(d)==before and d.tick_n==0


@pytest.mark.parametrize('cls',[LaplaceBank,MergedLaplaceBank])
@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64])
def test_normal_and_subnormal_readout_byte_parity(cls,dtype):
    b=cls(3,num_scales=8);b.reset_state(1,dtype=dtype)
    g=torch.Generator().manual_seed(7);state=torch.randn(b.state.shape,generator=g).to(dtype)
    # Preserve even legacy rounding of subnormal and signed zero values.
    tiny=torch.finfo(dtype).tiny*torch.finfo(dtype).eps
    state[0,0,0]=tiny;state[1,0,0]=-tiny;state[2,0,0]=-0.
    b.state=state
    left=torch.cat((state[:1],state[:-1]),dim=0);right=torch.cat((state[1:],state[-1:]),dim=0)
    legacy=torch.relu(state-.5*(left+right))
    assert torch.equal(b.time_cells().view(torch.uint8),legacy.view(torch.uint8))
    assert torch.equal(b.slow_profile().view(torch.uint8),state[4:].mean(0).view(torch.uint8))
    if cls is MergedLaplaceBank:assert torch.equal(b.context_summary().view(torch.uint8),state.mean(0).view(torch.uint8))
