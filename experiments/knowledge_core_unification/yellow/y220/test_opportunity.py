"""Synthetic method fixtures (not native evidence). Run with Y219/Y214 deps."""
import numpy as np
from opportunity import optimize
from shortcut_prewrite import propose as reference
from prewrite import envelope

def fixture():
    x=np.array([1.,0.,0.],np.float32)
    Q=np.array([[1.,1.,0.],[1.,0.,1.]])
    S=np.array([[.31,0.],[.95,0.]])
    y=np.array([0,1]); e=np.array([0.,1.],np.float32)
    eligible=np.array([True,False]); wn=np.ones(2)
    return S,Q,y,x,e,1.,eligible,wn

def test_tradeoff_preserves_protection_and_recovers():
    args=fixture()
    z,r=optimize(*args,teacher="scalar")
    S,Q,y,x,e,g,eligible,wn=args
    m,l,h=envelope(S,Q,y,e,g,z,wn)
    assert r["accepted"] and l[0]>=.01-3e-5 and l[1]>0
    assert r["teacher_dot"]>=r["scalar_dot"]-1e-6
    assert r["candidate_deficit"]<r["baseline_deficit"]-1e-5

def test_primary_keeps_teacher_and_source_floors():
    args=fixture()
    z,r=optimize(*args,teacher="direct")
    S,Q,y,x,e,g,eligible,wn=args
    m,l,h=envelope(S,Q,y,e,g,z,wn)
    ref,base=reference(*args)
    bm,bl,bh=envelope(S,Q,y,e,g,ref,wn)
    assert float(x.astype(np.float64)@z.astype(np.float64))>=base["teacher_dot"]-1e-6
    assert np.all(l>=bh-3e-5) and l[0]>0

def test_no_opportunity_keeps_reference():
    args=list(fixture());args[0]=np.array([[2.,0.],[0.,2.]])
    q,r=optimize(*args,teacher="direct");ref,_=reference(*args)
    assert not r["accepted"] and r["opportunity_rows"]==[] and np.array_equal(q,ref)
