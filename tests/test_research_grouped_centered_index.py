import torch
from ziwago.research.grouped_centered_index import GroupedCenteredIndex
def test_same_identity_views_do_not_compete():
    x=torch.eye(8,32)+1.;x=torch.nn.functional.normalize(x,dim=1);a=GroupedCenteredIndex(x.repeat_interleave(2,dim=0),[i for i in range(8) for _ in range(2)])
    for i,q in enumerate(x):
        r=a.select(q)
        assert r["status"]=="accept" and r["identity"]==i
