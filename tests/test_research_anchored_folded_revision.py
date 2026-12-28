import torch,pytest
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.anchored_folded_revision import anchored_revision
def test_anchored_folded_update_exact_constraints_and_infeasible_refusal():
    vocab=tuple(range(100));d=4;x=torch.tensor([[1.,0,0,0],[0.,1.,0,0]])
    cap=TrainingCapture("p","p","old_train","a"*64,vocab,"b"*64,x,torch.tensor([1,2]),2,2,0);w=torch.ones(2,dtype=torch.float64)
    l=WeightedTeacherLedger(vocab,"b"*64,d);ref=l.revise(add=((cap,w,receipt(cap,w)),),expected_sha256=l.sha256())
    current=x.clone();current[0,0]=2;current[1,1]=.5
    new=torch.tensor([[1.,0,1.,0],[0,1.,0,1.]])
    out,r=anchored_revision(ref,x,current,new,torch.tensor([3,4]))
    assert torch.allclose(current@out.materialize(),x@ref.materialize(),atol=1e-6,rtol=0)
    assert r["rounded_constraint_error"]<1e-6 and r["anchor_rank"]==2
    assert (new@out.materialize()).argmax(1).tolist()==[3,4]
    with pytest.raises(ValueError,match="infeasible"):anchored_revision(ref,x,current[:1].expand(2,-1).clone(),new,torch.tensor([3,4]))

def test_soft_anchor_matches_dense_ridge_delta_objective():
    from ziwago.research.anchored_folded_revision import soft_anchored_revision
    from ziwago.research.weighted_teacher_ledger import FoldedWeightedProjector
    vocab=(0,1,2);w0=torch.tensor([[.3,-.1],[.1,.2],[0.,.2]])
    ref=FoldedWeightedProjector(vocab,torch.tensor([0,1]),w0,torch.zeros(3),"a"*64)
    old=torch.tensor([[1.,0,0],[0.,1.,0]])
    cur=old.clone();cur[0,0]=.8
    new=torch.tensor([[1.,0,1.],[0,1.,1.]])
    out,report=soft_anchored_revision(ref,old,cur,new,torch.tensor([2,2]),retention_weight=3.)
    w=ref.materialize().double();o=old.double();r=cur.double();a=new.double()
    q=torch.cat((r*3**.5,a));y=torch.cat(((o@w-r@w)*3**.5,torch.nn.functional.one_hot(torch.tensor([2,2]),3).double()-1/3-a@w))
    expected=w+torch.linalg.solve(q.T@q+.01*torch.eye(3,dtype=torch.float64),q.T@y)
    assert torch.allclose(out.materialize().double(),expected,atol=1e-6,rtol=0)
