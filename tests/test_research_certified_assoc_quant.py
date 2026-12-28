import torch
from ziwago.research.certified_assoc_quant import CertifiedKeys
def test_quantized_certification_not_wrong_accept():
    g=torch.Generator().manual_seed(7);x=torch.nn.functional.normalize(torch.randn(40,224,generator=g),dim=1)
    for bits in (4,8):
        a=CertifiedKeys(x,bits)
        assert a.report()["resident_tensor_bytes"]<a.report()["original_bytes"]
        for q in x:
            r=a.select(q);s=x@q;v,ix=s.sort(descending=True)
            if r["status"]=="accept":assert r["identity"]==int(ix[0]) and v[0]>=.9 and v[0]-v[1]>=.1
        r=a.select(torch.zeros(224));assert r["status"]=="reject"
