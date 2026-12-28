import torch
import pytest
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.delta_posting_dht import DeltaPostingDHT
from ziwago.research.batched_delta_posting import retrieve_batched_window,retrieve_deduplicated_window
@pytest.mark.parametrize("hybrid",[True,False])
def test_batched_complete_exact_stale_and_workspace(hybrid):
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5).episodic;d=h.vsa_dht;d.shard_capacity=9
    q=[];g=torch.Generator().manual_seed(7)
    def add():
        u=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
        assert h.store_episode(u.ec,u.dg,u.ca3,error=.3,uncertainty=.3,context=h._context_ema)
        q.append(h.modality_codes(u.ec,u.dg,u.ca3,context=h._context_ema))
    for _ in range(9):add()
    ix=DeltaPostingDHT(d,hybrid=hybrid,reuse_immutable_receipt=True)
    for dedup in (False,True):
        for chunk in (1,3,16):
            panel=q+q[:4]
            assert retrieve_batched_window(ix,panel,chunk=chunk,deduplicate=dedup)==ix.retrieve_window(panel)
    assert retrieve_deduplicated_window(ix,q+q[:4])==ix.retrieve_window(q+q[:4])
    with pytest.raises(ValueError):retrieve_deduplicated_window(ix,q,max_queries=1)
    with pytest.raises(ValueError):retrieve_batched_window(ix,q,max_workspace_bytes=1)
    old=set(d.episodes_vsa);add();new=set(d.episodes_vsa)
    with pytest.raises(ValueError):retrieve_batched_window(ix,q)
    with pytest.raises(ValueError):retrieve_deduplicated_window(ix,q)
    ix.refresh(added=tuple(new-old),removed=tuple(old-new))
    assert retrieve_batched_window(ix,q,chunk=4)==ix.retrieve_window(q)
