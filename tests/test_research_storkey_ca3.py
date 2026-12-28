import torch,pytest
from ziwago.research.storkey_ca3 import storkey_update

def test_local_fields_against_explicit_pair_equation():
    g=torch.Generator().manual_seed(7);w=torch.randn(8,8,generator=g)*.1;w=(w+w.T)/2;w.fill_diagonal_(0)
    xi=torch.where(torch.rand(8,generator=g)>.5,1.,-1.)
    a=storkey_update(w,xi,decay=.9)
    b=w*.9;ref=b.clone()
    for i in range(8):
        for j in range(8):
            if i==j:continue
            hi=sum(b[i,k]*xi[k] for k in range(8) if k not in (i,j))
            hj=sum(b[j,k]*xi[k] for k in range(8) if k not in (i,j))
            ref[i,j]+=(xi[i]*xi[j]-xi[i]*hj-hi*xi[j])/8
    assert torch.allclose(a,ref.clamp(-1,1),atol=1e-7,rtol=0)

def test_zero_strength_native_hebb_and_invalid_guard():
    w=torch.zeros(8,8);xi=torch.tensor([1.,-1.]*4)
    expected=torch.outer(xi,xi)/8;expected.fill_diagonal_(0)
    assert torch.equal(storkey_update(w,xi,strength=0),expected)
    assert torch.equal(storkey_update(w,xi),expected)
    bad=w.clone();bad[0,1]=1.
    with pytest.raises(ValueError):storkey_update(bad,xi)
