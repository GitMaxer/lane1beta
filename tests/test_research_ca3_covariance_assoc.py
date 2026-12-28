import torch
from ziwago.research.ca3_covariance_assoc import CovarianceAssoc
def test_diag_and_full_first_step_exact_match_and_psd():
    w=torch.zeros(8,8);k=torch.tensor([1.,-1.]*4);v=-k
    d=CovarianceAssoc(8,"diag");f=CovarianceAssoc(8,"full")
    assert torch.equal(d.step(w,k,v),f.step(w,k,v))
    assert d.state_bytes()==64 and f.state_bytes()==512
    assert (d.p>0).all() and torch.linalg.eigvalsh(f.p).min()>0

def test_directional_surprise_inflates_revision_gain_and_zero_diagonal():
    a=CovarianceAssoc(8,"full");b=CovarianceAssoc(8,"surprise")
    w=torch.zeros(8,8);x=torch.tensor([1.,-1.]*4);y=-x
    for _ in range(10):
        w=a.step(w,x,y)
        b.step(w,x,y)
    v=a.step(w,x,-y);u=b.step(w,x,-y)
    assert not v.diag().count_nonzero() and not u.diag().count_nonzero()
    assert ((u@x)+y).square().mean()<((v@x)+y).square().mean()
