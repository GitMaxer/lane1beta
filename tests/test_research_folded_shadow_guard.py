import torch
import hashlib
import pytest
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.folded_shadow import FoldedShadowPlan

def test_fast_guard_refuses_equal_replacement_and_mutation():
    l=WeightedTeacherLedger((0,1,2),"c"*64,2)
    c=TrainingCapture("a","a","old_train",hashlib.sha256(b"a").hexdigest(),l.vocab,l.coordinates,torch.tensor([[1.,0.]]),torch.tensor([1]),1,1,0);w=torch.ones(1,dtype=torch.float64)
    l.revise(add=((c,w,receipt(c,w)),),expected_sha256=l.sha256())
    p=FoldedShadowPlan(l,fast_owner_guard=True)
    assert p.guard.fast and p.current(l)
    p.certificate.gamma=0.
    assert not p.current(l)
    p=FoldedShadowPlan(l,fast_owner_guard=True)
    h,x,y,w=l.active["a"];l.active["a"]=(h,x.clone(),y,w)
    assert not p.current(l)
    p=FoldedShadowPlan(l,fast_owner_guard=True);l.active["a"][1].add_(.01)
    assert not p.current(l)
    p=FoldedShadowPlan(l,fast_owner_guard=True);p.folded.common.add_(.01)
    assert not p.current(l)

def test_inference_tensor_full_hash_fallback():
    with torch.inference_mode():
        l=WeightedTeacherLedger((0,1,2),"c"*64,2)
        c=TrainingCapture("a","a","old_train",hashlib.sha256(b"a").hexdigest(),l.vocab,l.coordinates,torch.tensor([[1.,0.]]),torch.tensor([1]),1,1,0);w=torch.ones(1,dtype=torch.float64)
        l.revise(add=((c,w,receipt(c,w)),),expected_sha256=l.sha256())
        p=FoldedShadowPlan(l,fast_owner_guard=True);assert not p.guard.fast and p.current(l)
        l.active["a"][1].add_(.01);assert not p.current(l)
