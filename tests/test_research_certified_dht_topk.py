import torch,pytest
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.delta_posting_dht import DeltaPostingDHT
from ziwago.research.certified_dht_topk import retrieve_certified_window
def test_exact_native_prefix_bound_and_stale_refusal():
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=8).episodic;d=h.vsa_dht;d.shard_capacity=20
    g=torch.Generator().manual_seed(7);qs=[]
    def add():
        u=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
        assert h.store_episode(u.ec,u.dg,u.ca3,error=.3,uncertainty=.3,context=h._context_ema)
        qs.append(h.modality_codes(u.ec,u.dg,u.ca3,context=h._context_ema))
    for _ in range(20):add()
    ix=DeltaPostingDHT(d,hybrid=True)
    for p in (1,d.n_shards-1):
        for k in (1,5,50):
            a,r=retrieve_certified_window(ix,qs,prefix_count=p,top_k=k)
            assert a==ix.retrieve_window(qs,top_k=k)
            assert all(v["strict_prune_upper"] is None or v["strict_prune_upper"]<v["kth_score"] for v in r)
    add()
    with pytest.raises(ValueError):retrieve_certified_window(ix,qs)
