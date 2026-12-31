import torch
import torch.nn.functional as F
from experiments.knowledge_core_unification.purple_vsa2_unit_population_patch_p208.load import patched_module

def test_two_stage_unit_population_threshold():
    m=patched_module();g=torch.tensor([.1,-.4,.7],dtype=torch.float64)
    for scale in (0.,1e-20,1e-13,1e-10,1e-6,1.,2.):
        x=torch.tensor([.4,.2,.3],dtype=torch.float64)*scale;x.requires_grad_();z=F.normalize(x,dim=0);refz=z/z.norm() if z.detach().norm()>1e-6 else z;ref=torch.autograd.grad(refz@g,x)[0];y=F.normalize(x.detach(),dim=0);got=m._population_vjp(y,g);n=x.detach().norm();got=m._unit_vjp(x.detach(),got) if n>1e-12 else got/1e-12;assert torch.allclose(m._population_normalize(y),refz.detach(),rtol=1e-10,atol=1e-10);assert torch.allclose(got,ref,rtol=1e-10,atol=1e-7)
