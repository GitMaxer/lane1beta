import torch
from ziwago.research.interference_anchor_selection import select_anchors
def test_source_budget_determinism_and_rank_aware_choice():
    x=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]]);labels=torch.tensor([0,0,0,0]);delta=torch.tensor([[2.],[1.]])
    assert select_anchors(x,labels,delta,per_label=2,rank_aware=False).tolist()==[0,1]
    assert select_anchors(x,labels,delta,per_label=2,rank_aware=True).tolist()==[0,2]
    labels=torch.tensor([0,0,1,1]);a=select_anchors(x,labels,delta,per_label=1)
    assert a.tolist()==[0,2]

def test_folded_source_score_drift_matches_dense_with_common_multiplicity():
    from ziwago.research.interference_anchor_selection import folded_source_drift
    from ziwago.research.weighted_teacher_ledger import FoldedWeightedProjector
    a=FoldedWeightedProjector(tuple(range(100)),torch.tensor([1,2]),torch.tensor([[1.,2.],[.2,.3]]),torch.tensor([.01,.02]),"a"*64)
    b=FoldedWeightedProjector(a.vocab,torch.tensor([2,4]),torch.tensor([[2.,3.],[.1,.2]]),torch.tensor([.04,.05]),"b"*64)
    x=torch.tensor([[1.,.5],[1.,2.]])
    d=folded_source_drift(a,b,[x])[0]
    expected=float((x.double()@(b.materialize().double()-a.materialize().double())).norm())
    assert abs(d-expected)<1e-10

def test_folded_signed_loss_matches_dense_and_does_not_promote_improvement():
    from ziwago.research.interference_anchor_selection import folded_source_loss_increase,select_by_priority
    from ziwago.research.weighted_teacher_ledger import FoldedWeightedProjector
    a=FoldedWeightedProjector((11,12,13,14,15),torch.tensor([0,2]),torch.tensor([[0.,.1],[.2,.3]]),torch.tensor([.01,.02]),"a"*64)
    b=FoldedWeightedProjector(a.vocab,torch.tensor([2,4]),torch.tensor([[.2,.5],[.1,.2]]),torch.tensor([.04,.05]),"b"*64)
    x=torch.tensor([[1.,.5],[1.,2.]])
    ids=torch.tensor([15,12]);w=torch.tensor([.5,2.])
    y=torch.nn.functional.one_hot(torch.tensor([4,1]),5).double()-1/5
    p0=x.double()@a.materialize().double();p1=x.double()@b.materialize().double()
    expected=float((((p1-y).square()-(p0-y).square()).sum(1)*w).sum())
    z=folded_source_loss_increase(a,b,[(x,ids,w)])[0]
    assert abs(z-expected)<1e-10
    # Beneficial score movement can be larger than harmful movement;
    # rank on positive signed loss, not absolute change.
    assert select_by_priority(x,torch.tensor([0,0]),torch.tensor([0.,.1]),per_label=1,rank_aware=False).tolist()==[1]
