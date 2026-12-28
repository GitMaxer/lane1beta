from types import SimpleNamespace
import torch
from ziwago.research.cam_mesh_ternary import encode_ternary,decode_ternary
from ziwago.research.cam_residual_certificate import signed_bound
from ziwago.research.cam_mesh_weighted_certificate import _linear_bound

def test_signed_bound_exact_source_and_monotonic():
    g=torch.Generator().manual_seed(123)
    for n in (8,31):
        for rec in (False,True):
            base=torch.rand(n,3,generator=g);base[base<.3]=0.
            targets=torch.randint(n,(n,3),generator=g)
            credit=torch.randn(6,n,generator=g)*.05
            credit[2].zero_();wire=encode_ternary(credit,feedback=True);q=decode_ternary(wire)
            elig=[torch.rand(n,3,generator=g) for _ in range(6)]
            samples=[SimpleNamespace(da_phasic=.3+t*.15,nmda_gain=.5+.1*t) for t in range(6)]
            density,quant,worst,_=_linear_bound(base,targets,credit,q,elig,samples,.02,.7,6,wire.scale,rec)
            actual,tight,old,_=signed_bound(base,targets,credit,q,elig,samples,.02,.7,6,wire.scale,rec)
            assert torch.equal(actual,quant) and torch.equal(old,worst)
            assert bool(((density.double()-quant.double()).abs()<=tight+1e-12).all())
            assert bool((tight<=worst).all())
