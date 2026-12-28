import hashlib
import pytest
import torch
from ziwago.research.chunked_eligibility_receipt import ChunkedEligibilityReceipt
from ziwago.research.eligibility_receipt_archive import pack,restore
def test_shared_clock_archive_and_continuation():
    g=torch.Generator().manual_seed(7);n,w=19,64
    rho=torch.rand(n,generator=g,dtype=torch.float64)*.1+.9
    a=torch.where(torch.rand(n,w,generator=g)>.2,rho[:,None],0.)
    b=torch.where(torch.rand(n,w,generator=g)>.7,torch.rand(n,w,generator=g,dtype=torch.float64),0.)
    r=ChunkedEligibilityReceipt(w);r.add(a[:10],b[:10],rho[:10]);binding="ab"*32;blob=pack(r,binding);sha=hashlib.sha256(blob).hexdigest()
    z=restore(blob,binding,sha);assert torch.equal(r.endpoint(),z.endpoint())
    for q in (r,z):q.add(a[10:],b[10:],rho[10:])
    assert torch.equal(r.endpoint(),z.endpoint())
    with pytest.raises(ValueError):restore(blob,"cd"*32,sha)
    with pytest.raises(ValueError):restore(blob[:-1]+bytes([blob[-1]^1]),binding,sha)
