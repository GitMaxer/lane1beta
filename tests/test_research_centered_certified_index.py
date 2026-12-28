import torch
from ziwago.research.centered_certified_index import CenteredCertifiedIndex
def test_train_center_preserves_distinct_residual_identity():
    x=torch.eye(16,32)*.1+1.;x=torch.nn.functional.normalize(x,dim=1);a=CenteredCertifiedIndex(x)
    assert a.select(a.mean)["status"]=="uncertain"
    for i,q in enumerate(x):
        r=a.select(q)
        if r["status"]=="accept":assert r["identity"]==i
