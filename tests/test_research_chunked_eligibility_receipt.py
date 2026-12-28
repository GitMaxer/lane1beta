import torch
import pytest
from ziwago.research.chunked_eligibility_receipt import ChunkedEligibilityReceipt
from ziwago.research.sparse_eligibility_receipt import SparseEligibilityReceipt
def test_chunked_surviving_receipt_initial_and_resets():
    g=torch.Generator().manual_seed(7);n,w=19,64
    rho=torch.rand(n,generator=g,dtype=torch.float64)*.1+.9
    a=torch.where(torch.rand(n,w,generator=g)>.2,rho[:,None],0.)
    b=torch.where(torch.rand(n,w,generator=g)>.7,torch.rand(n,w,generator=g,dtype=torch.float64),0.)
    r=ChunkedEligibilityReceipt(w);s=SparseEligibilityReceipt(w);initial=torch.rand(w,generator=g,dtype=torch.float64);expected=initial.clone()
    for i in range(n):
        expected=a[i]*expected+b[i];s.add(a[i],b[i],float(rho[i]))
    for i in range(0,n,4):r.add(a[i:i+4],b[i:i+4],rho[i:i+4])
    assert torch.allclose(r.endpoint(initial),expected,atol=1e-14,rtol=0)
    assert r.report()["surviving_events"]==s.report()["surviving_events"]
    with pytest.raises(ValueError):r.add(a,b,rho*2)
