"""Same physical held-target law when the FP decay coefficient rounds to one."""
import math
from decimal import Decimal, localcontext
import pytest
import torch
from ziwago.cortex.tiled_glia import TiledGlialControl
from ziwago.organism.trainer_handoff import data_sha256

@pytest.mark.parametrize('tau',[1e8,1e9,1e10])
@pytest.mark.parametrize('mode',['on','phantom'])
def test_actual_slow_native_reaction_and_awake_exposure(tau,mode):
    g=TiledGlialControl(4,3,tau_c=tau,mode=mode)
    x=torch.ones(4,3); target=float(g.reaction_target(x.mean(dim=1))[0])
    expected=[]
    for i in range(32):
        g.step(x,1.)
        with localcontext() as ctx:
            ctx.prec=80
            expected.append(float(Decimal.from_float(target)*(
                1-(-Decimal(i+1)/Decimal.from_float(tau)).exp())))
        assert torch.all(g.C>0)
        assert torch.allclose(g.C.double(),torch.full((4,),expected[-1],dtype=torch.float64),rtol=3e-6,atol=0.)
    assert torch.allclose(g.G.double(),torch.full((4,),sum(expected),dtype=torch.float64),rtol=3e-6,atol=0.)
    assert torch.equal(g.age,torch.full((4,),32.))

@pytest.mark.parametrize('dtype,tau',[(torch.float32,1e9),(torch.float64,1e18)])
def test_same_equation_signed_approach_and_real_noop(dtype,tau):
    g=TiledGlialControl(5,tau_c=tau)
    # Signed helper control includes an artificial negative target; native
    # reaction_target continues to rectify to nonnegative calcium sources.
    c=torch.tensor([0.,1.,1.,1.,0.],dtype=dtype)
    t=torch.tensor([.05,0.,1.,2.,-.05],dtype=dtype)
    with localcontext() as ctx:
        ctx.prec=80
        decay=(-Decimal(1)/Decimal.from_float(tau)).exp()
        expected=torch.tensor([float(Decimal.from_float(float(b))+
                                     (Decimal.from_float(float(a))-Decimal.from_float(float(b)))*decay)
                               for a,b in zip(c,t)],dtype=dtype)
    result=g.reaction(c,t,1.)
    assert torch.equal(result,expected)
    assert result[0]>0 and result[4]<0 and result[1]==c[1]

@pytest.mark.parametrize('mode',['on','phantom','off'])
def test_ordinary_native_trajectory_exact_vs_legacy_reaction(mode):
    a=TiledGlialControl(4,3,mode=mode); b=TiledGlialControl(4,3,mode=mode)
    b.reaction=lambda C,target,dt:target+(C-target)*math.exp(-float(dt)/b.tau_c)
    for i in range(32):
        x=torch.linspace(0,2,12).reshape(4,3)*((i%5)/4)
        kw=dict(dt=(.5,1.,2.)[i%3],awake=i%4!=3,iota=(i%3-1)*.025,readiness=torch.linspace(0,1,4),retention_ok=i%6!=0)
        assert torch.equal(a.step(x,**kw),b.step(x,**kw))
        assert data_sha256(a.export_state_dict())==data_sha256(b.export_state_dict())

def test_slow_sleep_advances_calcium_but_not_awake_exposure():
    g=TiledGlialControl(4,3,tau_c=1e9)
    g.step(torch.ones(4,3),1.,awake=False)
    assert torch.all(g.C>0) and torch.count_nonzero(g.G)==0 and torch.count_nonzero(g.age)==0


def _mixed_reaction_oracle(c,t,tau):
    # Use the represented operands in the original PyTorch arithmetic
    # dtype, then an independent high-precision held-target equation.
    dtype=torch.result_type(c,t)
    a,b=torch.broadcast_tensors(c.to(dtype),t.to(dtype))
    with localcontext() as ctx:
        ctx.prec=80
        decay=(-Decimal(1)/Decimal.from_float(tau)).exp()
        expected=[float(Decimal.from_float(float(y))+(Decimal.from_float(float(x))-Decimal.from_float(float(y)))*decay)
                  for x,y in zip(a.flatten(),b.flatten())]
    return torch.tensor(expected,dtype=dtype).reshape(a.shape)


@pytest.mark.parametrize('tau',[1e9,1e18])
@pytest.mark.parametrize('direction',[1.,-1.])
def test_mixed_dtype_vector_C_scalar_target_stable_and_legacy_dtype(tau,direction):
    g=TiledGlialControl(3,tau_c=tau)
    c=torch.tensor([0.,1.,-1.],dtype=torch.float32)
    t=torch.tensor(.05*direction,dtype=torch.float64)
    result=g.reaction(c,t,1.);oracle=_mixed_reaction_oracle(c,t,tau)
    assert result.dtype==torch.float32 and torch.equal(result,oracle)
    assert float(result[0])*direction>0 and result[1]==c[1] and result[2]==c[2]


@pytest.mark.parametrize('tau',[1e9,1e18])
def test_mixed_dtype_scalar_C_vector_target_stable_and_legacy_dtype(tau):
    g=TiledGlialControl(3,tau_c=tau)
    c=torch.tensor(0.,dtype=torch.float64)
    t=torch.tensor([.05,-.05,0.],dtype=torch.float32)
    result=g.reaction(c,t,1.);oracle=_mixed_reaction_oracle(c,t,tau)
    assert result.dtype==torch.float32 and torch.equal(result,oracle)
    assert result[0]>0 and result[1]<0 and result[2]==0
    c=torch.tensor(1.,dtype=torch.float64)
    result=g.reaction(c,t,1.)
    assert torch.equal(result,_mixed_reaction_oracle(c,t,tau)) and torch.equal(result,torch.ones_like(t))


@pytest.mark.parametrize('reverse',[False,True])
def test_ordinary_mixed_scalar_expression_raw_exact(reverse):
    g=TiledGlialControl(3,tau_c=2500.)
    c=torch.tensor([0.,1.,-1.],dtype=torch.float32)
    t=torch.tensor(.05,dtype=torch.float64)
    if reverse:c,t=t,c
    legacy=t+(c-t)*math.exp(-1./g.tau_c)
    result=g.reaction(c,t,1.)
    assert result.dtype==legacy.dtype and torch.equal(result,legacy)
