import torch
import pytest
from ziwago.research.ca3_inhibitory_bias import inhibitory_matrix
def test_symmetric_bound_and_diagonal():
    w=torch.zeros(64,64);v=inhibitory_matrix(w,1.)
    assert torch.equal(v,v.T) and not v.diag().count_nonzero() and v[0,1]==-1/64
    with pytest.raises(ValueError):inhibitory_matrix(w,3.)
