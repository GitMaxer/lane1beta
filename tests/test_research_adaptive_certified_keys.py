import torch
from ziwago.research.adaptive_certified_keys import AdaptiveCertifiedKeys
def test_mixed_bounds_all_rows_and_near_threshold():
    g=torch.Generator().manual_seed(7);x=torch.nn.functional.normalize(torch.randn(40,224,generator=g),dim=1)
    for cap in (.05,.075,.1):
        a=AdaptiveCertifiedKeys(x,cap)
        assert sorted(int(i) for p in a.parts for i in p[2])==list(range(len(x)))
        for q in list(x)+list(torch.nn.functional.normalize(x+.03*torch.randn(x.shape,generator=g),dim=1)):
            lo,hi,z=a.bounds(q);s=x@q
            assert bool((lo<=s).all() and (hi>=s).all())
            r=a.select(q);v,ix=s.sort(descending=True)
            if r["status"]=="accept":assert r["identity"]==int(ix[0]) and v[0]>=.9 and v[0]-v[1]>=.1
            if r["status"]=="reject":assert v[0]<.9
