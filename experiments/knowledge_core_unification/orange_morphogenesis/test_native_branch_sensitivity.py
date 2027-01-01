import numpy as np
import pytest
torch=pytest.importorskip('torch')
from copy import deepcopy
from ziwago.core.dendrite import DendriticTree
from .native_branch_sensitivity import local_branch_response
def test_actual_native_tree_zero_and_directional_derivative():
    t=DendriticTree(12,64,7,seed=4521)
    rng=torch.Generator().manual_seed(4522)
    x=torch.randn(1,64,generator=rng)*.05;s=torch.zeros(1,12);ap=torch.full((1,12),-65.)
    actual=deepcopy(t);g=actual.step(x,s,apical_potential=ap,dt=1)
    before=t.branch_v.clone();base,J,changes=local_branch_response(t,x,s,ap,actual.somatic_prediction())
    assert np.allclose(base,g.detach().numpy()[0],atol=1e-6) and J.shape==(12,7) and np.isfinite(J).all()
    assert torch.equal(t.branch_v,before) and t.d==64 and t.mask.shape==(64,)
    with pytest.raises(ValueError):local_branch_response(t,x,s,ap,actual.somatic_prediction()+.1)
    assert changes>=0
