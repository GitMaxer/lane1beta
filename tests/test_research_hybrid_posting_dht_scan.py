import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.hybrid_posting_dht_scan import compile_index,retrieve,still_current
from ziwago.research.packed_dht_scan import scalar_oracle
def test_hybrid_posting_current_native_score():
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=7).episodic
    g=torch.Generator().manual_seed(7);qs=[]
    for i in range(16):
        out=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
        assert h.store_episode(out.ec,out.dg,out.ca3,error=.3,uncertainty=.3,context=h._context_ema)
        qs.append(h.modality_codes(out.ec,out.dg,out.ca3,context=h._context_ema))
    d=h.vsa_dht;s=compile_index(d)
    for q in qs:
        a=retrieve(s,q);b=scalar_oracle(d,q)
        assert all(a[k]==v for k,v in b.items())
    assert still_current(d,s.snapshot)
    from ziwago.research.hybrid_posting_dht_scan import compile_window,retrieve_window
    import pytest
    ix,receipt=compile_window(d)
    assert len(retrieve_window(d,ix,receipt,qs))==len(qs)
    out=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
    assert h.store_episode(out.ec,out.dg,out.ca3,error=.6,uncertainty=.3,context=h._context_ema)
    with pytest.raises(ValueError):retrieve_window(d,ix,receipt,qs)
