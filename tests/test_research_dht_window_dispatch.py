import torch
import pytest
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.delta_posting_dht import DeltaPostingDHT
from ziwago.research.dht_window_dispatch import WindowDispatch,calibrate_source_dispatch,retrieve_dispatched_window

def test_frozen_dispatch_calibration_and_limits():
    rows=[dict(query_count=10,distinct_codes=1,method_ns=dict(dedup=10,scalar_dedup=1)),dict(query_count=100,distinct_codes=100,method_ns=dict(dedup=1,scalar_dedup=10))]
    p=calibrate_source_dispatch(rows);assert p.select(10,1)=="scalar" and p.select(100,100)=="batch"
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=11).episodic;d=h.vsa_dht;d.shard_capacity=9
    q=[];g=torch.Generator().manual_seed(7)
    def add():
        u=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
        assert h.store_episode(u.ec,u.dg,u.ca3,error=.3,uncertainty=.3,context=h._context_ema)
        q.append(h.modality_codes(u.ec,u.dg,u.ca3,context=h._context_ema))
    for _ in range(9):add()
    ix=DeltaPostingDHT(d,hybrid=True,reuse_immutable_receipt=True)
    for p in (WindowDispatch(0),WindowDispatch(1.01)):
        a,r=retrieve_dispatched_window(ix,q+q[:4],p)
        assert a==ix.retrieve_window(q+q[:4]) and r["unique"]==len({tuple(tuple(c) for c in z) for z in q}) and not r["execution_permitted"]
    a,r=retrieve_dispatched_window(ix,q,WindowDispatch(0),max_workspace_bytes=1)
    assert a==ix.retrieve_window(q) and r["method"]=="scalar"
    with pytest.raises(ValueError):retrieve_dispatched_window(ix,q,p,max_queries=1)
    add()
    with pytest.raises(ValueError):retrieve_dispatched_window(ix,q,p)
