import pytest
import torch
from ziwago.research.packed_resource_seed import direct_seed
def test_direct_seed_exact_empty_columns_and_outlier():
    mask=torch.rand(64,128,generator=torch.Generator().manual_seed(7))>.4
    mask[:,0]=False;mask[:,1]=True
    u=torch.where(mask,torch.full((1,128),.42),torch.full((1,128),.97))
    u[0,2]=.35;u[1,3]=.1
    s=direct_seed(u,mask)
    assert torch.equal(s.materialize(mask).view(torch.int32),u.view(torch.int32))
    assert s.storage()<u.numel()*4/2
    with pytest.raises(ValueError):direct_seed(torch.rand_like(u),mask)
    with pytest.raises(ValueError):direct_seed(torch.zeros_like(u),mask)
