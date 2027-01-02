"""Independent circular support and circle/Cartesian box extrema checks."""
from fractions import Fraction
from math import cos,sin,pi,ceil,floor,fsum,sqrt
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange_integration import phase_arc_geometry as g

def F(x):return Fraction.from_float(float(x))

def cosine(x):return cos(2*pi*float(x%1))

def arc_oracle(center,radius):
    center,radius=F(center)if not isinstance(center,Fraction)else center,F(radius)if not isinstance(radius,Fraction)else radius
    if radius>=Fraction(1,2):return -1.,1.
    lo,hi=center-radius,center+radius
    vals=[cosine(lo),cosine(hi)]
    if ceil(lo)<=floor(hi):vals.append(1.)
    if ceil(lo-Fraction(1,2))<=floor(hi-Fraction(1,2)):vals.append(-1.)
    return min(vals),max(vals)

def weighted_range(bounds,weights):
    w=[F(v)for v in weights];total=sum(w)
    return (fsum(float(a/total)*x[0]for a,x in zip(w,bounds)),
            fsum(float(a/total)*x[1]for a,x in zip(w,bounds)))

def check_contains(out,low,high,tol=2e-15):
    assert -1<=out.lower<=out.upper<=1 and not out.execution_permitted
    assert out.lower<=low+tol and out.upper>=high-tol

def test_arc_support_independent_fraction_extrema_and_nextafter():
    rng=np.random.default_rng(41101);n=0
    boundary=np.array([np.nextafter(v,direction)for v in (-1e6,-999999.,-1.,-.5,-.25,0.,.25,.5,1.,999999.,1e6)for direction in (-np.inf,np.inf)if abs(np.nextafter(v,direction))<=1e6])
    for d in (1,32,128,256):
        for k in range(12):
            p=rng.uniform(-1e6,1e6,d);q=rng.uniform(-1e6,1e6,d)
            p[:min(d,len(boundary))]=boundary[:min(d,len(boundary))]
            r=rng.choice([0.,1e-15,2e-10,.125,.25,.499999999,.5],d);s=rng.choice([0.,2e-10,.125,.25,.5],d)
            w=10**rng.uniform(-180,6,d);w[0]=1.
            a=g.PhaseArcs(p,r,0);b=g.PhaseArcs(q,s,0)
            o=g.resonance_bounds(a,b,weights=w)
            bounds=[arc_oracle(F(x)-F(y),min(F(.5),F(z)+F(t)))for x,y,z,t in zip(p,q,r,s,strict=True)]
            check_contains(o,*weighted_range(bounds,w));n+=d
            # Integer bind separate independent arcs; radius saturates circle.
            z=g.bind_arcs(a,b,inverse=bool(k%2));query=g.exact_phase(q)
            out=g.resonance_bounds(query,z,weights=w)
            truth=[arc_oracle(F(y)-F(x)-( -F(y) if k%2 else F(y)),min(F(.5),F(u)+F(v)))for x,y,u,v in zip(p,q,r,s,strict=True)]
            check_contains(out,*weighted_range(truth,w))
    assert n==5004
    a=g.exact_phase(np.array([np.nextafter(0.,-np.inf),-1e6,1e6]))
    assert np.all((0<=a.center)&(a.center<1)) and not a.center.flags.writeable
    check_contains(g.resonance_bounds(a,g.exact_phase(np.zeros(3))),1.,1.)
    for kwargs in ((-1.1,0.),(.5,.4),(float('nan'),0.),(0.,float('inf')),(True,1.)):
        with pytest.raises(ValueError):g.ResonanceInterval(*kwargs)
    with pytest.raises(ValueError):g.phase_cell(np.zeros(257),np.zeros(257,dtype=int))
    with pytest.raises(ValueError):g.phase_cell([np.inf],[0])
    with pytest.raises(ValueError):g.phase_cell([np.nan],[1])
    full=g.phase_cell([np.nan],[0]);check_contains(g.resonance_bounds(full,g.exact_phase([0.])), -1,1)

def circle_box_oracle(code,L,query):
    lo=2*np.asarray(code,dtype=float)/L-1;hi=2*(np.asarray(code,dtype=float)+1)/L-1
    u=np.array([cos(2*pi*float(F(query)%1)),sin(2*pi*float(F(query)%1))])
    pts=[u,-u]
    # Vertices of circular arcs cut by the axis-aligned box.
    for i in range(2):
        for a in (lo[i],hi[i]):
            z=sqrt(max(0.,1-a*a))
            for sign in (-1,1):
                p=np.zeros(2);p[i]=a;p[1-i]=sign*z;pts.append(p)
    vals=[float(u@p)for p in pts if (p>=lo-2e-15).all()and(p<=hi+2e-15).all()]
    return None if not vals else (min(vals),max(vals))

def test_circle_box_independent_endpoint_support():
    rng=np.random.default_rng(41102)
    # Exact phase grid incl cardinal and near-boundary, arbitrary extreme turns.
    p=np.r_[np.linspace(0,1,129),[np.nextafter(v,d)for v in (0.,.25,.5,.75,1.)for d in (-np.inf,np.inf)],rng.uniform(-1e6,1e6,300)]
    q=rng.uniform(-1e6,1e6,len(p));count=0
    for bit in (1,2,4,8):
        codes=np.concatenate([g._cartesian_codes(p[j:j+256],bit)[0]for j in range(0,len(p),256)]);L=1<<bit
        for t,x,code in zip(p,q,codes,strict=True):
            oracle=circle_box_oracle(code,L,x)
            circle=g.circle_box_bounds([x],[t],bit);box=g.cartesian_box_bounds([x],[t],bit)
            truth=cosine(F(t)-F(x));check_contains(circle,truth,truth);check_contains(box,truth,truth)
            if oracle is not None:
                check_contains(circle,*oracle);check_contains(box,*oracle);count+=1
    assert count>1700
    assert g._circle_box_arcs.cache_info().maxsize==16384
    # Invalid types/ranges and empty dimensions fail closed.
    for b in (0,9,True,np.int64(2)):
        with pytest.raises(ValueError):g.circle_box_bounds([0.],[0.],b)
    with pytest.raises(ValueError):g.circle_box_bounds([0.],[np.nan],4)
