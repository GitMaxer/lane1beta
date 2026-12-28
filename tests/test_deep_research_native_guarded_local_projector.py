import torch
from tools.probes.deep_research.native_guarded_local_projector import TraceGuard,guarded_column_write

def test_direction_guard_prevents_old_margin_degradation():
    w=torch.tensor([[.8,.2,.1],[.1,.2,.3]],dtype=torch.float32)
    trace=torch.tensor([[1.,0.],[0.,1.]])
    targets=torch.tensor([0,2])
    guard=TraceGuard(w,trace,targets,margin=.1);norm=w.double().norm(dim=0)
    # Pushing EOS up on an old content row must stop at protected margin.
    r=guarded_column_write(w,torch.tensor([1.,0.]),2,1.0,norm,4.,guard)
    assert r["guard_limited"] and abs(float(w[0,0]-w[0,2])-.1)<1e-5
    assert guard.check(w)<1e-8

def test_guarded_update_preserves_previously_satisfied_and_does_not_worsen_unsatisfied():
    w=torch.tensor([[.1,.3,.2],[.1,.2,.3]],dtype=torch.float32)
    trace=torch.tensor([[1.,0.]])
    guard=TraceGuard(w,trace,torch.tensor([0]),margin=.1);norm=w.double().norm(dim=0)
    old=w.clone()
    x=guarded_column_write(w,torch.tensor([1.,0.]),1,.1,norm,2.,guard)
    assert x["applied_step"]==0 and torch.equal(old,w)
    x=guarded_column_write(w,torch.tensor([1.,0.]),0,.1,norm,2.,guard)
    assert x["applied_step"]>0
