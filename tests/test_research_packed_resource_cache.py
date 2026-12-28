import torch
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.research.packed_resource_cache import ResourceCheckpointCache
def test_same_owner_mask_checkpoint_dedup_and_eviction():
    m=torch.ones(16,16,dtype=torch.bool);u=torch.ones(16,16);a=PackedResourceState(u,m);c=ResourceCheckpointCache(300)
    assert c.capture("a",a,m);n=c.bytes;assert c.capture("a",a,m) and c.bytes==n
    assert c.restore("b",u,m) is None and c.restore("a",u,~m) is None
    r=c.restore("a",u,m);assert torch.equal(r.materialize(m),u)
    a.step(torch.ones(16),1.,1.,m);v=a.materialize(m);assert c.capture("a",a,m) and c.evictions==1
    assert c.restore("a",u,m) is None and c.restore("a",v,m) is not None
