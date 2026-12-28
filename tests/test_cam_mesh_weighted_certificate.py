"""Frozen weighted residual bound and conservative nonlinear row gate."""
import torch,pytest
from types import SimpleNamespace
from ziwago.research.cam_mesh_weighted_certificate import _linear_bound,certify_rows
from ziwago.research.cam_mesh_ternary import encode_ternary,decode_ternary

def test_time_varying_weighted_bound():
    x=torch.tensor([[.2,-.8],[.4,.1],[-.3,.7],[.1,-.2]],dtype=torch.float32)
    wire=encode_ternary(x);q=decode_ternary(wire);w=torch.ones(2,2)*.5
    targets=torch.tensor([[0,1],[0,1]])
    trace=[torch.ones_like(w)*a for a in (.01,.9,.03,.7)]
    samples=[SimpleNamespace(da_phasic=.3,nmda_gain=.9) for _ in trace]
    d,z,b,tv=_linear_bound(w,targets,x,q,trace,samples,.1,1.,4,wire.scale,True)
    assert bool(((d-z).double().abs()<=b+1e-12).all()) and float(tv.max())>0.

def test_row_certificate_stable_and_uncertain():
    w=torch.tensor([[.5,.5],[.01,.99],[0.,0.]])
    q=torch.tensor([[.001,-.001],[-.01,.01],[0.,0.]])
    bound=torch.tensor([[.000001,.000001],[.001,.001],[0.,0.]],dtype=torch.float64)
    r,estimate,safe,stable=certify_rows(w,q,bound,.001)
    assert not r["admitted"] and safe[0] and not stable[1] and safe[2]

def test_invalid_bound_reject():
    with pytest.raises(ValueError):certify_rows(torch.ones(2,2),torch.zeros(2,2),-torch.ones(2,2),.001)
