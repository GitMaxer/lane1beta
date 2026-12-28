import torch
from ziwago.research.projector_rank_certificate import RankCertificate
from ziwago.organism.trainer_handoff import data_sha256
def test_same_value_group_tie_refused_and_bound():
    w=torch.tensor([[3.,1.,1.,0.],[1.,2.,2.,0.]],dtype=torch.float32)
    c=RankCertificate(w,data_sha256(w));x=torch.tensor([[1.,0.],[0.,1.]],dtype=torch.float32)
    r,exact,err=c.certify(x);native=(x@w).double()
    assert r[0]["certified"] and r[0]["winner"]==0 and not r[1]["certified"]
    assert bool(((native-exact.index_select(1,c.index)).abs()<=err.index_select(1,c.index)).all())
    assert c.current(w);w[0,0]+=1.;assert not c.current(w)
    # Original snapshot: true softmax of actual native FP32 scores within
    # full-vocab multiplicity-aware interval only for strict winner.
    p=c.probability_bounds(r,exact,err)
    assert p[0][0]<=float(torch.softmax(native[0],0)[0])<=p[0][1] and p[1] is None
