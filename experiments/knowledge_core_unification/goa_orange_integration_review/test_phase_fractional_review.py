"""Independent rational winding union and qualified lifted support."""
from fractions import Fraction
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange_integration import phase_arc_geometry as g,phase_fractional_geometry as f
from experiments.knowledge_core_unification.goa_orange_integration_review.test_phase_arc_review import F,arc_oracle,weighted_range,check_contains,cosine

def branch_oracle(a,b,ratio):
    # All unwrapped winding residues; use exact rational rather than
    # implementation's rearrangement into 0..n-1 evenly spaced centers.
    r=min(F(.5),F(b[1])+abs(ratio)*F(a[1]))
    intervals=[arc_oracle(F(b[0])-ratio*(F(a[0])+k),r)for k in range(ratio.denominator)]
    return min(x[0]for x in intervals),max(x[1]for x in intervals)

def test_all_528_rationals_and_independent_winding_oracle():
    rng=np.random.default_rng(41103);n=0
    boundary=[np.nextafter(v,d)for v in (-1.,-.5,-.25,0.,.25,.5,1.)for d in (-np.inf,np.inf)]
    for num in range(-16,17):
        for den in range(1,17):
            ratio=Fraction(num,den);p=boundary[(num+den)%len(boundary)];q=float(rng.uniform(-1e6,1e6));r=float(rng.choice([0.,1e-14,.03,.25,.5]));s=float(rng.choice([0.,.02,.5]))
            a=g.PhaseArcs([p],[r],0);b=g.PhaseArcs([q],[s],0)
            branches=f.fractional_wrapped_branches(a,num,den);assert branches.branches==ratio.denominator
            assert np.all((0<=branches.centers)&(branches.centers<1))and not branches.centers.flags.writeable and not branches.radii.flags.writeable
            got=f.branch_resonance(b,branches);check_contains(got,*branch_oracle((p,r),(q,s),ratio));n+=1
    assert n==528
    for d in (32,128,256):
        a=rng.uniform(-1e6,1e6,d);b=rng.uniform(-1e6,1e6,d);r=rng.choice([0.,.0001,.25],d);s=rng.choice([0.,.01],d);w=10**rng.uniform(-180,6,d);w[0]=1.
        for ratio in (Fraction(3,2),Fraction(-16,15),Fraction(0,1),Fraction(16,1),Fraction(-1,16)):
            x=g.PhaseArcs(a,r,0);y=g.PhaseArcs(b,s,0);branches=f.fractional_wrapped_branches(x,ratio.numerator,ratio.denominator)
            out=f.branch_resonance(y,branches,weights=w)
            oracle=[branch_oracle((p,u),(q,v),ratio)for p,q,u,v in zip(a,b,r,s,strict=True)]
            check_contains(out,*weighted_range(oracle,w))
    # Noninteger ambiguity retains both windings; explicitly represented lift resolves.
    wrapped=f.fractional_wrapped_branches(g.phase_cell([.25],[16]),1,2)
    for query in (.125,.625):
        got=f.branch_resonance(g.exact_phase([query]),wrapped);assert got.lower<-.99 and got.upper==1.
    lifted=f.fractional_lifted_arc(f.lifted_phase_cell([1.25],16,4),1,2)
    assert g.resonance_bounds(g.exact_phase([.625]),lifted).lower>.99
    assert g.resonance_bounds(g.exact_phase([.125]),lifted).upper<-.99

def test_observed_dyadic_lift_exact_cells_extreme_declared_range_and_arithmetic():
    vals=[-2048.,np.nextafter(2048.,-np.inf)]
    for v in (-2047.,-1024.5,-1.,-.25,0.,.25,1.,1024.5,2047.):
        vals.extend((np.nextafter(v,-np.inf),v,np.nextafter(v,np.inf)))
    p=np.asarray(vals)
    for bits in (0,1,4,8,12,16):
        lifted=f.lifted_phase_cell(p,bits,12);uniform=f.uniform_lifted_cell(p,bits,12)
        assert np.array_equal(lifted.lo,uniform.lo)and np.array_equal(lifted.hi,uniform.hi)
        assert (lifted.lo<=p).all()and(p<=lifted.hi).all()
        for v,a,b in zip(p,lifted.lo,lifted.hi,strict=True):
            L=1<<bits;index=F(v)*L;lower=index.numerator//index.denominator
            assert F(a)==Fraction(lower,L)and F(b)==Fraction(lower+1,L)
        for ratio in (Fraction(-16,1),Fraction(1,16),Fraction(-15,16),Fraction(3,2),Fraction(0,1)):
            arc=f.fractional_lifted_arc(lifted,ratio.numerator,ratio.denominator)
            for i,(l,h)in enumerate(zip(lifted.lo,lifted.hi,strict=True)):
                u,z=ratio*F(l),ratio*F(h);oracle=arc_oracle((u+z)/2,abs(z-u)/2)
                check_contains(g.resonance_bounds(g.exact_phase([0.]),g.PhaseArcs([arc.center[i]],[arc.radius[i]],0)),*oracle)
    # Constructor's detached explicit lifted domain, not observed winding precision.
    cell=f.LiftedPhaseCell(np.array([-1e6,999999.99999]),np.array([-999999.99999,1e6]),0)
    for ratio in (Fraction(16,1),Fraction(-16,3),Fraction(1,16)):
        arc=f.fractional_lifted_arc(cell,ratio.numerator,ratio.denominator)
        for i,(l,h)in enumerate(zip(cell.lo,cell.hi,strict=True)):
            u,z=ratio*F(l),ratio*F(h);check_contains(g.resonance_bounds(g.exact_phase([0.]),g.PhaseArcs([arc.center[i]],[arc.radius[i]],0)),*arc_oracle((u+z)/2,abs(z-u)/2))
    for value in (2048.,np.nextafter(-2048.,-np.inf),np.nan,np.inf):
        with pytest.raises(ValueError):f.lifted_phase_cell([value],16,12)
    for num,den in ((17,1),(1,17),(1,0),(True,1),(1,True)):
        with pytest.raises(ValueError):f.fractional_wrapped_branches(g.exact_phase([0.]),num,den)

def test_forged_branch_overflow_canonical_validation_and_immutability():
    # Pre-fix public branch constructor admitted large raw center 1e16
    # and falsely returned near -1 instead of actual wrapped cosine +1.
    bad=[([[1e16]],[[0.]],0,1),([[1.]],[[0.]],0,1),([[-.1]],[[0.]],0,1),([[0.]],[[0.]],0,True),([[0.]],[[0.]],8193,1),([[0.]],[[.51]],0,1),([[0.]],[[np.nan]],0,1),([[0.]],[[0.]],0,17),([[0.]]*257,[[0.]]*257,0,1)]
    for args in bad:
        with pytest.raises(ValueError):f.PhaseBranches(*args)
    center=np.array([[.25]]);rad=np.array([[.01]]);b=f.PhaseBranches(center,rad,1,1)
    center[0,0]=.75;rad[0,0]=.5
    assert b.centers[0,0]==.25 and b.radii[0,0]==.01 and not b.centers.flags.writeable
