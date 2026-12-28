import torch
from ziwago.research.rotated_certified_keys import block_rotate,RotatedCertifiedKeys
def test_block_rotation_isometry_and_sound_certificates():
    x=torch.nn.functional.normalize(torch.randn(16,224,generator=torch.Generator().manual_seed(7)),dim=1)
    for group in (8,16,32):
        r=block_rotate(x,group)
        assert torch.allclose(r@r.T,x.double()@x.double().T,atol=1e-12,rtol=1e-12)
        a=RotatedCertifiedKeys(x,group)
        for q in x:
            t=a.select(q);v,ix=(x@q).sort(descending=True)
            if t["status"]=="accept":assert t["identity"]==int(ix[0]) and v[0]>=.9 and v[0]-v[1]>=.1
        assert a.select(torch.zeros(224))["status"]=="reject"
