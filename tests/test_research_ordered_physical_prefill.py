import pytest
import torch
from ziwago.research.ordered_physical_prefill import chunk_poles

def test_chunk_permutation_changes_order_not_norm():
    q=torch.tensor([1.,0.,0.,0.]);x=torch.eye(4)
    a=chunk_poles(q,x);b=chunk_poles(q,x.flip(0))
    assert all(torch.equal(x,y) for x,y in zip(a,b[::-1]))
    assert all(torch.allclose(x.norm(),q.norm()) for x in a)
    assert not torch.equal(a[0],a[-1])

def test_invalid_chunk_input():
    with pytest.raises(ValueError):chunk_poles(torch.ones(4),torch.zeros(4,4))
    with pytest.raises(ValueError):chunk_poles(torch.ones(4),torch.ones(2,4))
