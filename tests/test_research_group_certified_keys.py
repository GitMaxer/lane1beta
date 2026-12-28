import torch
from ziwago.research.group_certified_keys import GroupCertifiedKeys
def test_group_bound_and_packed_bytes():
    x=torch.nn.functional.normalize(torch.randn(16,224,generator=torch.Generator().manual_seed(7)),dim=1)
    for group in (8,16,32):
        a=GroupCertifiedKeys(x,group)
        assert a.report()["resident_tensor_bytes"]<a.report()["original_bytes"]
        for q in x:
            r=a.select(q);v,ix=(x@q).sort(descending=True)
            if r["status"]=="accept":assert r["identity"]==int(ix[0]) and v[0]>=.9 and v[0]-v[1]>=.1
        assert a.select(torch.zeros(224))["status"]=="reject"
