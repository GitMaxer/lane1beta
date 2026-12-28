import torch
import pytest
from ziwago.research.weighted_teacher_ledger import FoldedWeightedProjector
from ziwago.research.folded_rank_certificate import FoldedRankCertificate,digest

def test_folded_certificate_all_vocab_probability_without_index():
    f=FoldedWeightedProjector(tuple(range(100)),torch.tensor([4,8]),torch.tensor([[2.,1.],[0.,3.]]),torch.zeros(2),"source")
    c=FoldedRankCertificate(f,digest(f));x=torch.tensor([[1.,0.],[0.,1.],[-1.,-1.]])
    r,z,e=c.certify(x);p=c.probability_bounds(r,z,e);native=x@f.materialize()
    assert [v["winner"] for v in r]==[4,8,None]
    for i in (0,1):
        q=float(native[i].double().softmax(0)[r[i]["winner"]]);assert p[i][0]<=q<=p[i][1]
    assert p[2] is None and c.current(f)
    f.values[0,0]=4.
    assert not c.current(f)
    with pytest.raises(ValueError):FoldedRankCertificate(f,c.folded_sha256)

def test_single_implicit_winner_and_duplicate_explicit_refusal():
    f=FoldedWeightedProjector((0,1,2),torch.tensor([0,2]),torch.tensor([[1.,1.]]),torch.tensor([2.]),"s")
    c=FoldedRankCertificate(f,digest(f));r,_,_=c.certify(torch.tensor([[1.],[-1.]]))
    assert r[0]["winner"]==1 and r[1]["winner"] is None

def test_mutated_certificate_bound_refused():
    f=FoldedWeightedProjector((0,1,2),torch.tensor([0]),torch.tensor([[2.]]),torch.tensor([1.]),"s")
    c=FoldedRankCertificate(f,digest(f));c.abs.zero_()
    assert not c.current(f)
    with pytest.raises(ValueError):c.certify(torch.tensor([1.]))
