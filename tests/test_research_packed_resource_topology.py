import torch,pytest
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.research.packed_resource_topology import rebind_after_resets
def test_same_final_reset_and_unreceipted_refusal():
    m=torch.ones(8,8,dtype=torch.bool);u=torch.full(m.shape,.4);u[1,2]=.2
    a=PackedResourceState(u,m);n=m.clone();n.flatten()[3]=False
    try:rebind_after_resets(a,m,n,torch.tensor([4]))
    except ValueError:pass
    else:raise AssertionError("unreceipted topology accepted")
    assert torch.equal(a.materialize(m),u)
    r=rebind_after_resets(a,m,n,torch.tensor([3,5,5]));u.flatten()[[3,5]]=1.
    assert torch.equal(a.materialize(n),u) and r["same_final_reset_edges"]==1

def test_sparse_modal_rebase_after_rebirth():
    from ziwago.research.packed_resource_topology import rebase_modal
    m=torch.ones(8,8,dtype=torch.bool);u=torch.full(m.shape,.4)
    a=PackedResourceState(u,m);ix=torch.tensor([0,8,16,24,32,40]);rebind_after_resets(a,m,m,ix);u.flatten()[ix]=1.
    r=rebase_modal(a,m)
    assert r["exceptions_before"]==6 and r["exceptions_after"]==2
    assert torch.equal(a.materialize(m).view(torch.int32),u.view(torch.int32))
