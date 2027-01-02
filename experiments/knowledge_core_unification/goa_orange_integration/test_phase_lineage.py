from dataclasses import replace
import numpy as np
import pytest
from .phase_lineage import PhaseBindingScope
from .phase_arc_geometry import phase_cell,exact_phase,resonance_bounds,bind_arcs,TAU

def test_same_atom_cancellation_not_numeric_equality():
    p=np.linspace(0,1,32,endpoint=False);k=np.full(32,4);a=phase_cell(p,k);scope=PhaseBindingScope('basis',32)
    token=scope.observe(a,'context');x=scope.atom(token);same=scope.atom(token)
    canceled=scope.bind(x,same,inverse=True);e=scope.evaluate(canceled)
    assert np.array_equal(e.center,np.zeros(32))and np.array_equal(e.radius,np.zeros(32))
    other=scope.atom(scope.observe(a,'context'))
    distinct=scope.evaluate(scope.bind(x,other,inverse=True))
    assert (distinct.radius>0).all() and distinct.logical_bits==2*a.logical_bits
    with pytest.raises(ValueError):scope.atom(replace(token))
    with pytest.raises(ValueError):scope.evaluate(replace(x))
    with pytest.raises(ValueError):PhaseBindingScope('basis',32).evaluate(x)

def test_shared_context_resonance_contains_exact_product_and_tighter():
    rng=np.random.default_rng(25501)
    for d in (32,128,256):
        p,q,c=rng.uniform(-2,2,(3,d));k=np.full(d,4)
        pa=phase_cell(p,k);ca=phase_cell(c,k);qa=exact_phase(q)
        s=PhaseBindingScope('basis',d)
        a,b,ctx=(s.atom(s.observe(v,l))for v,l in ((pa,'a'),(qa,'q'),(ca,'ctx')))
        a2=s.bind(a,ctx);b2=s.bind(b,ctx)
        shared=s.resonance(a2,b2)
        independent=resonance_bounds(bind_arcs(pa,ca),bind_arcs(qa,ca))
        full=float(np.mean(np.cos(TAU*(p-q))))
        assert shared.lower<=full<=shared.upper and independent.lower<=full<=independent.upper
        assert shared.upper-shared.lower<independent.upper-independent.lower
        # Same actual token reused through multiple algebraic steps.
        x=s.bind(s.bind(a,ctx),ctx,inverse=True)
        assert s.evaluate(x).logical_bits==pa.logical_bits and np.allclose(s.evaluate(x).center,pa.center)

def test_scope_and_multiplicity_caps():
    s=PhaseBindingScope('x',1,max_atoms=2,max_expressions=32)
    a=s.atom(s.observe(phase_cell([.2],[4]),'a'))
    x=a
    for _ in range(15):x=s.bind(x,a)
    with pytest.raises(ValueError):s.bind(x,a)
    s.observe(exact_phase([0.]),'b')
    with pytest.raises(ValueError):s.observe(exact_phase([0.]),'c')

def test_read_only_scope_configuration():
    s=PhaseBindingScope('a',1,max_atoms=1,max_expressions=2)
    a=s.atom(s.observe(exact_phase([0.]),'a'))
    for name,value in (('basis','b'),('planes',2),('max_atoms',2),('max_expressions',9)):
        with pytest.raises(AttributeError):setattr(s,name,value)
    with pytest.raises(ValueError):s.observe(exact_phase([0.]),'b')
