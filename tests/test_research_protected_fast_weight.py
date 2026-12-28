import torch
from ziwago.research.protected_fast_weight import FastWeight
def test_protected_delta_exact_refusal():
    w=FastWeight(3,2);a=torch.tensor([1.,0.,0.]);b=torch.tensor([1.,1.,0.]);x=torch.tensor([1.,-1.]);y=-x
    assert w.write(a,x)
    assert w.write(b,y,a[None])
    assert torch.allclose(w.predict(a),x.double()) and torch.allclose(w.predict(b),y.double())
    assert w.write(a,y,b[None])
    assert torch.allclose(w.predict(a),y.double()) and torch.allclose(w.predict(b),y.double())
    old=w.w.clone()
    assert not w.write(a,x,a[None])
    assert torch.equal(w.w,old)
