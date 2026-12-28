import torch
from ziwago.research.progressive_certified_keys import ProgressiveCertifiedKeys
def test_progressive_bounds_and_triage():
    g=torch.Generator().manual_seed(7);x=torch.nn.functional.normalize(torch.randn(40,224,generator=g),dim=1)
    for group in (16,32):
        a=ProgressiveCertifiedKeys(x,group)
        for q in list(x)+list(torch.nn.functional.normalize(x+.03*torch.randn(x.shape,generator=g),dim=1)):
            for refine in (False,True):
                lo,hi,z=a._bounds(q,refine);s=x@q
                assert bool((lo<=s).all() and (hi>=s).all())
            r=a.select(q);v,ix=(x@q).sort(descending=True)
            if r["status"]=="accept":assert r["identity"]==int(ix[0]) and v[0]>=.9 and v[0]-v[1]>=.1
            if r["status"]=="reject":assert v[0]<.9
        assert not a.select(torch.zeros(224))["refined"]
