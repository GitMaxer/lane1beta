import torch,hashlib,pytest
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.research.packed_resource_checkpoint import pack_state,restore_state
from ziwago.research.resource_column_archive import unpack
def test_streaming_bound_checkpoint_with_exception_and_continuation():
    g=torch.Generator().manual_seed(7);m=torch.rand(32,64,generator=g)>.5
    u=torch.where(m,torch.rand(64,generator=g)[None],torch.ones(1,64));u[0,0]=.123
    a=PackedResourceState(u,m);a.step(torch.rand(64,generator=g),1.,1.,m)
    b=pack_state(a,m);d=hashlib.sha256(b).hexdigest();r=restore_state(b,m,d)
    assert pack_state(r,m)==b and torch.equal(unpack(b,m,d),a.materialize(m))
    for _ in range(5):
        p=torch.rand(64,generator=g);a.step(p,1.,1.,m);r.step(p,1.,1.,m)
    assert torch.equal(a.materialize(m).view(torch.int32),r.materialize(m).view(torch.int32))
    with pytest.raises(ValueError):restore_state(b,~m,d)
    with pytest.raises(ValueError):restore_state(b[:-1]+bytes([b[-1]^1]),m,d)
