import torch,pytest
from encoder_guard import basis,direction

def fixture():
 g=torch.Generator().manual_seed(436)
 x=torch.randn(6,16,generator=g);x[5]=0
 B,_=basis(x)
 U=torch.randn(16,8,generator=g)
 return B,U
def test_basis_ignores_zero_and_preserves_rows():
 B,U=fixture();assert B.shape==(5,16);assert torch.allclose(B@B.T,torch.eye(5,dtype=torch.double),atol=1e-8)
@pytest.mark.parametrize('cap',[0.,.1,1.])
def test_projection_and_matched_control(cap):
 B,U=fixture();p,a=direction(U,B,'projection',cap=cap);c,b=direction(U,B,'norm_control',cap=cap)
 assert (B@p.double()).norm()<1e-6
 assert abs(float(p.norm()-c.norm()))<1e-6
 assert p.norm()<=U.norm()*cap+1e-6
 assert a['same_norm_ratio']==b['same_norm_ratio']
@pytest.mark.parametrize('ach',[0.,.5,1.])
def test_adaptive(ach):
 B,U=fixture();p,a=direction(U,B,'adaptive',ach=ach)
 assert a['alpha']==.5+.5*ach;assert p.norm()<=U.norm()
 assert torch.allclose(B@p.double(),(1-a['alpha'])*(B@U.double()),atol=1e-6)
@pytest.mark.parametrize('cap',[-1.,1.1,float('nan')])
def test_invalid_cap(cap):
 B,U=fixture()
 with pytest.raises(ValueError):direction(U,B,'projection',cap=cap)
def test_empty_and_bad_ach():
 with pytest.raises(ValueError):basis(torch.zeros(5,16))
 B,U=fixture()
 with pytest.raises(ValueError):direction(U,B,'adaptive',ach=None)
