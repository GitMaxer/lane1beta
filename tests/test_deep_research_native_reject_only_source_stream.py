import torch
import pytest
from tools.probes.deep_research.native_reject_only_source_stream import SourceRejectStream
from tools.probes.deep_research.native_source_state_admission import source_state_admission

def test_stream_exact_binary_decision_full_gate_randomized():
    rng=torch.Generator().manual_seed(6621);order=tuple(f"p{i}" for i in range(7));keys=tuple((p,j,9 if j==2 else j+1) for p in order for j in range(3))
    for _ in range(128):
        c=torch.randn(len(keys),generator=rng,dtype=torch.double)
        r=torch.randn(len(keys),generator=rng,dtype=torch.double)
        cc=c+.2*torch.randn(len(keys),generator=rng,dtype=torch.double)
        rr=r+.2*torch.randn(len(keys),generator=rng,dtype=torch.double)
        keep=torch.rand(len(keys),generator=rng)>.05
        kk=tuple(k for k,a in zip(keys,keep.tolist(),strict=True) if a);x=cc[keep];y=rr[keep]
        full=source_state_admission(keys,c,r,kk,x,y,eos_token=9)
        s=SourceRejectStream(order,keys,c,r,eos_token=9)
        assert s.status()["status"]=="pending"
        for p in order:
            mask=torch.tensor([k[0]==p for k in kk]);q=tuple(k for k in kk if k[0]==p)
            z=s.observe_whole_prompt(p,q,x[mask],y[mask])
            if z["status"]=="rejected":break
            if z["status"]=="admitted":assert z["complete_source_inventory"]
        assert s.status()["admitted"]==full["admitted"]
def test_fail_closed_order_and_accept_completeness():
    pre=(("a",0,1),);x=torch.tensor([.1]);s=SourceRejectStream(("a","b"),pre,x,x,eos_token=9)
    with pytest.raises(ValueError):s.observe_whole_prompt("b",(),torch.empty(0),torch.empty(0))
    assert s.observe_whole_prompt("a",pre,x,x)["status"]=="pending"
    assert s.observe_whole_prompt("b",(),torch.empty(0),torch.empty(0))["status"]=="admitted"
    with pytest.raises(RuntimeError):s.observe_whole_prompt("b",(),torch.empty(0),torch.empty(0))
