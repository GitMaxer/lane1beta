import torch
import pytest
from ziwago.research.episodic_rank_adapter import EpisodicRankAdapter,SourceAddressGate
def test_rank_adapter_and_source_veto():
    g=torch.Generator().manual_seed(7);w=torch.zeros(64,20);x=torch.randn(2,64,generator=g);t=torch.tensor([3,5]);a=EpisodicRankAdapter(w,x,t,list(range(20)));out=a.materialize(w)
    assert torch.equal((x@out).argmax(1),t) and a.report()["factor_bytes"]<a.report()["dense_delta_bytes"]
    with pytest.raises(ValueError):a.materialize(w+1.)
    q=torch.eye(3);s=SourceAddressGate([[1,2,9],[3,4,9],[5,6,9]],q)
    assert s.select([1,2,9],q[0])["identity"]==0 and s.select([1,4,9],q[0])["identity"] is None
