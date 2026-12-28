import torch
import pytest
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.posting_dht_scan import build,retrieve,still_current
from ziwago.research.packed_dht_scan import scalar_oracle
def test_actual_native_posting_exact_and_stale():
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=7).episodic
    g=torch.Generator().manual_seed(7);qs=[]
    for i in range(12):
        out=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
        assert h.store_episode(out.ec,out.dg,out.ca3,error=.3,uncertainty=.3,context=h._context_ema)
        qs.append(h.modality_codes(out.ec,out.dg,out.ca3,context=h._context_ema))
    d=h.vsa_dht;s=build(d)
    for q in qs:
        a=retrieve(s,q);b=scalar_oracle(d,q)
        assert all(a[k]==v for k,v in b.items())
    assert still_current(d,s)
    with pytest.raises(ValueError):build(d,max_posting_bytes=1)
    out=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False);h.store_episode(out.ec,out.dg,out.ca3,error=.5,uncertainty=.3,context=h._context_ema)
    assert not still_current(d,s)
