from types import SimpleNamespace
import pytest
import numpy as np
torch=pytest.importorskip('torch')
from ziwago.core.dendrite import DendriticTree
from .exact_native_branch_sensitivity import observe_dendrite_calls,exact_local_response
def test_observed_exact_native_call_and_original_method_restore():
    tree=DendriticTree(12,64,7,seed=4571);x=torch.randn(1,64)*.1;s=torch.zeros(1,12);ap=torch.full((1,12),-65.)
    original=type(tree).step
    with observe_dendrite_calls([SimpleNamespace(dendrite=tree)]) as calls:
        real=tree.step(x,s,apical_potential=ap)
    assert type(tree).step is original and tuple(calls)==(0,)
    actual_state=tree.branch_v.clone()
    base,J,_=exact_local_response(calls[0])
    assert np.array_equal(base,real.numpy()[0]) and J.shape==(12,7)
    assert torch.equal(actual_state,tree.branch_v)
    bad=list(calls[0]);bad[5]=bad[5]+.1
    with pytest.raises(ValueError):exact_local_response(tuple(bad))
