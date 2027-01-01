import numpy as np
from .retentive_weights import protections,quantize,unpack
from .balanced_packing import balanced_quantize
from .geometry import make_geometry

def test_adversarial_active_constraint_rounding():
    # Two equal-mass disjoint groups, fractional increments bias naive rounding.
    P=np.zeros((2,32),dtype=bool);P[0,:16]=True;P[1,16:]=True
    # Group totals exactly 32768, but fractional remainders favor one side.
    counts=np.full(32,2048.)
    counts[:4]+=[.6,.6,.6,-1.8]
    counts[16:18]+=[.7,-.7]
    counts[18:20]+=[.7,-.7]
    c,ok=quantize(counts/65536,P)
    b,passed,method=balanced_quantize(counts/65536,P)
    assert passed
    x=unpack(b,P);assert np.array_equal(P@(x*65536),[32768,32768])
    assert np.max(abs(x*65536-counts))<1.00001
    if not ok:assert method=="balanced"

def test_guards_not_relaxed():
    g=make_geometry(8,"bridge");P=protections(g.omega)
    w=np.full(32,.001);w[0]=1-w[1:].sum()
    c,ok,method=balanced_quantize(w,P)
    assert not ok
    assert np.array_equal(unpack(c,P),np.ones(32)/32)
