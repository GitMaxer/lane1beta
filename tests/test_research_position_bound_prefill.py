import torch,pytest
from ziwago.research.position_bound_prefill import position_pole
def test_position_same_bag_angle_and_reverse():
    q=torch.randn(64,generator=torch.Generator().manual_seed(12));x=torch.randn(3,64,generator=torch.Generator().manual_seed(14));ids=(1,2,3)
    a=position_pole(q,ids,x,"bag");b=position_pole(q,ids[::-1],x.flip(0),"bag")
    assert torch.equal(a,b)
    f=position_pole(q,ids,x,"forward");r=position_pole(q,ids,x,"reverse")
    assert not torch.equal(f,r)
    for p in (a,f,r):
        assert torch.allclose(p.norm(),q.norm()) and abs(float(torch.nn.functional.cosine_similarity(q,p,dim=0))-.95)<1e-6
def test_invalid_position():
    with pytest.raises(ValueError):position_pole(torch.ones(4),(1,),torch.zeros(1,4),"bag")
