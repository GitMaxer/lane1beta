import torch,pytest
from ziwago.research.cam_sparse_mesh import sparse_add
from ziwago.organism.trainer_handoff import data_sha256

def test_exact_support_sequential_fp32():
    g=torch.Generator().manual_seed(123)
    for n in (33,128,1025,8192):
        a,b=torch.zeros(n),torch.zeros(n)
        for t in range(9):
            z=torch.randn(n,generator=g);c=torch.randn(n,generator=g)
            z[z.abs()<.8]=0.;c[c.abs()<.4]=-0.
            gain=.035*(.5+t*.1)
            a.add_(gain*z*c,alpha=1./6)
            k=sparse_add(b,z,c,gain,6,sparse=True)
            assert k==int((z.ne(0)&c.ne(0)).sum())
            assert data_sha256(a)==data_sha256(b)

def test_reject_nonfinite_even_zero_credit():
    z=torch.tensor([float("nan"),1.]);c=torch.tensor([0.,1.])
    with pytest.raises(ValueError):sparse_add(torch.zeros(2),z,c,.1,2,sparse=True)
