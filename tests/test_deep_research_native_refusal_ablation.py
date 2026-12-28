import torch
import pytest
from tools.probes.deep_research.native_refusal_ablation import replay_conditions,replace_exact_eos,replace_exact_projector
from tools.probes.deep_research.native_split_local_projector import local_split_delta
from tools.probes.deep_research.native_orthogonal_local_projector import OrthogonalTraceProjector

def test_same_mixed_inventory_and_separate_negative_controls():
    cs={r.name:r for r in replay_conditions(("A","B"),("U1","U2"))}
    assert cs["AB_only"].lessons==("A","B") and cs["U_only"].lessons==("U1","U2")
    assert cs["AB_then_U"].lessons==cs["AB_then_U_frozen_EOS"].lessons
    assert cs["U_then_AB"].lessons==("U1","U2","A","B")
    assert sorted(cs["AB_then_U"].lessons)==sorted(cs["U_then_AB"].lessons)
    assert cs["AB_then_U_frozen_EOS"].freeze_eos

def test_freeze_eos_preserves_actual_column_and_content_updates():
    w=torch.tensor([[.1,.2,.3,.2],[.1,1.,.3,.1],[.1,.1,.2,.3]])
    X=torch.tensor([[1.,0.,0.]]);x=torch.tensor([1.,1.,0.]);old=w.clone()
    g=OrthogonalTraceProjector(w,X)
    r=local_split_delta(w,x,x@w,0,3,gain=.2,anchor_norms=w.double().norm(dim=0),
                        orthogonal=g,audit_support=True,competition="waterfill",freeze_eos=True)
    assert 0 in r["actual_columns"] and 3 not in r["actual_columns"] and r["eos_step"]==0.
    z=local_split_delta(w,x,x@w,3,3,gain=.2,anchor_norms=w.double().norm(dim=0),
                        orthogonal=g,audit_support=True,competition="waterfill",freeze_eos=True)
    assert z["actual_columns"]==[] and torch.equal(w[:,3],old[:,3])

def test_restore_one_column_and_full_projector_even_on_exception():
    w=torch.arange(12.).view(3,4);before=w.clone();phys=[17]
    def pin():return (tuple(w.flatten().tolist()),tuple(phys))
    def pp():return tuple(phys)
    def evaluate():return w.clone()
    rep=torch.tensor([7.,8.,9.])
    out=replace_exact_eos(w,3,rep,evaluate=evaluate,pin=pin,physiology_pin=pp)
    assert torch.equal(out[:,3],rep) and torch.equal(out[:,:3],before[:,:3]) and torch.equal(w,before)
    def fail():raise RuntimeError("test")
    with pytest.raises(RuntimeError,match="test"):
        replace_exact_eos(w,3,rep,evaluate=fail,pin=pin,physiology_pin=pp)
    assert torch.equal(w,before)
    out=replace_exact_projector(w,torch.zeros_like(w),evaluate=evaluate,pin=pin,physiology_pin=pp)
    assert torch.equal(out,torch.zeros_like(w)) and torch.equal(w,before)
