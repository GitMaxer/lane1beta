import hashlib,pytest,torch
from tools.probes.deep_research.owner_archive.resource_column_archive import pack,unpack,archive_info
def test_exact_mask_bound_archive_with_exceptions_and_dense():
    g=torch.Generator().manual_seed(7);m=torch.rand(32,64,generator=g)>.5
    u=torch.where(m,torch.rand(64,generator=g)[None],torch.ones(1,64));u[0,0]=.123
    b=pack(u,m);d=hashlib.sha256(b).hexdigest();assert torch.equal(u.view(torch.int32),unpack(b,m,d).view(torch.int32))
    assert archive_info(b)["archive_bytes"]<u.numel()*4
    with pytest.raises(ValueError):unpack(b,~m,d)
    with pytest.raises(ValueError):unpack(b[:-1]+bytes([b[-1]^1]),m,d)
    u=torch.rand(32,64,generator=g);b=pack(u,m);assert archive_info(b)["mode"]=="dense" and torch.equal(unpack(b,m,hashlib.sha256(b).hexdigest()),u)

def test_modal_representative_reduces_morphology_exceptions():
    m=torch.ones(32,16,dtype=torch.bool);u=torch.full(m.shape,.4);u[0]=1.
    a=pack(u,m);b=pack(u,m,modal=True)
    assert len(b)<len(a) and archive_info(b)["exceptions"]==16
    assert torch.equal(unpack(b,m,hashlib.sha256(b).hexdigest()),u)
