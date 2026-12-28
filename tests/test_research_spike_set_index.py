import torch
from ziwago.research.spike_set_index import PackedSpikeSet,SpikeSetFusion

def test_packed_dice_matches_exact_and_empty_is_not_evidence():
    g=torch.Generator().manual_seed(7);x=torch.rand(19,137,generator=g)<.23;x[0]=False
    q=torch.rand(137,generator=g)<.2;p=PackedSpikeSet(x)
    a=2*(x&q).sum(1).double()/(x.sum(1)+q.sum()).clamp_min(1)
    assert torch.equal(p.score(q),a)
    assert p.score(x[0])[0]==0
def test_fusion_certificates_match_exact_reference():
    g=torch.Generator().manual_seed(5);x=torch.nn.functional.normalize(torch.randn(16,64,generator=g),dim=1);s=torch.rand(16,137,generator=g)<.15
    a=SpikeSetFusion(x,s)
    for i in range(len(x)):
        for q,b in ((x[i],s[i]),(x[i]+.1*torch.randn(64,generator=g),s[i])):
            z=a.center.transform(q);v=torch.stack([a.center.transform(t) for t in x]);score=.75*(v.double()@z.double())+.25*a.support.score(b)
            r=a.select(q,b);sort,ix=score.sort(descending=True)
            if r["status"]=="accept":
                assert r["identity"]==int(ix[0]) and sort[0]>=.8 and sort[0]-sort[1]>=.1
