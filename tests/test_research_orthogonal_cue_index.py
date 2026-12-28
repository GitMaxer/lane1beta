import torch
from ziwago.research.orthogonal_cue_index import OrthogonalCueIndex
def test_slot_certificate_on_low_rank_and_full_rank_keys():
    g=torch.Generator().manual_seed(7);b=torch.randn(4,224,generator=g);x=torch.nn.functional.normalize(torch.randn(16,4,generator=g)@b,dim=1)
    for mode in ("online","svd"):
        a=OrthogonalCueIndex(x,4,mode);assert a.report()["resident_tensor_bytes"]<a.report()["original_bytes"]
        for q in x:
            r=a.select(q);v,ix=(x@q).sort(descending=True)
            if r["status"]=="accept":assert r["identity"]==int(ix[0]) and v[0]>=.9 and v[0]-v[1]>=.1
        assert a.select(torch.zeros(224))["status"]=="reject"
