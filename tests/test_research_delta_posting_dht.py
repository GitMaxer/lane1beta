import torch
import pytest
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.delta_posting_dht import DeltaPostingDHT
from ziwago.research.packed_dht_scan import scalar_oracle
@pytest.mark.parametrize("hybrid",[False,True])
def test_delta_actual_native_eviction_and_unknown_refusal(hybrid):
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=7).episodic;d=h.vsa_dht;d.shard_capacity=8
    g=torch.Generator().manual_seed(7);qs=[]
    def add():
        out=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
        assert h.store_episode(out.ec,out.dg,out.ca3,error=.3,uncertainty=.3,context=h._context_ema)
        qs.append(h.modality_codes(out.ec,out.dg,out.ca3,context=h._context_ema))
    for _ in range(8):add()
    ix=DeltaPostingDHT(d,hybrid=hybrid);old=set(d.episodes_vsa);add();new=set(d.episodes_vsa)
    assert not ix.fresh()
    with pytest.raises(ValueError):ix.refresh(added=tuple(new-old),removed=())
    ix.refresh(added=tuple(new-old),removed=tuple(old-new));assert ix.fresh()
    for q,r in zip(qs,ix.retrieve_window(qs)):
        assert all(r[k]==v for k,v in scalar_oracle(d,q).items())
    ep=min(d.episodes_vsa);d._evict_episode(ep);ix.refresh(added=(),removed=(ep,))
    assert ix.fresh()
