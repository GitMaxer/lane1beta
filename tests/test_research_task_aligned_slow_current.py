import torch
import pytest
from ziwago.research.task_aligned_slow_current import TaskAlignedSlowCurrent
def test_source_supervised_current_bounded_without_label_inference():
    g=torch.Generator().manual_seed(7);m=torch.randn(12,4,generator=g);r=torch.rand(12,8,generator=g);y=torch.arange(12)%3
    a=TaskAlignedSlowCurrent(m,r,y,3)
    assert a.current(m[0],2).shape==(8,) and float(a.current(m[0],2).abs().max())<=2
    with pytest.raises(ValueError):TaskAlignedSlowCurrent(m,r,torch.zeros_like(y),3)
    with pytest.raises(ValueError):a.current(m[0],9)
