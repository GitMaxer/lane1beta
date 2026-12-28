import torch
import pytest
from ziwago.research.dg_homeostatic_threshold import update
def test_usage_penalizes_frequent_cells():
    t=torch.zeros(8);u=torch.tensor([10.,0.,0.,0.,0.,0.,0.,0.]);x=update(t,u,10,1)
    assert x[0]>0 and x[1]<0 and x.abs().max()<=.6
    with pytest.raises(ValueError):update(t,u,11,1)
