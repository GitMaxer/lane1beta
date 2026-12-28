import torch,pytest
from ziwago.research.negative_conflict_weights import negative_weights
def test_observed_overlap_only_and_bounds():
    x=torch.tensor([[1.,0.],[0.,1.]]);n=torch.tensor([[1.,0.],[-1.,-1.]])
    w,r=negative_weights(x,n)
    assert torch.allclose(w,torch.tensor([.1,1.],dtype=torch.float64)) and not r["execution_permitted"]
    with pytest.raises(ValueError):negative_weights(x,torch.zeros(1,2))
