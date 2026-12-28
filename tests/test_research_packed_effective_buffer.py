import torch
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.research.packed_effective_buffer import effective_into
def test_effective_buffer_preserves_bits_and_object_identity():
    g=torch.Generator().manual_seed(7);mask=torch.rand(64,32,generator=g)<.6;u=torch.where(mask,torch.full((64,32),.6),torch.ones(64,32));u[mask.nonzero()[0].tolist()[0],mask.nonzero()[0].tolist()[1]]=.3
    a=PackedResourceState(u,mask);s=torch.randn(64,32,generator=g);f=torch.randn(64,32,generator=g)*.1;b=torch.empty_like(s);p=b.data_ptr()
    expected=s.clone().add_(f).mul_(mask).mul_(u).mul_(1.12)
    out=effective_into(a,b,s,f,mask,1.12)
    assert out.data_ptr()==p and torch.equal(out.view(torch.int32),expected.view(torch.int32))
