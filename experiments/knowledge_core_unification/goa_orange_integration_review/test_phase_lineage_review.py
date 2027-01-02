"""Independent G83 local identity correlation, bounded algebra and oracle."""
from dataclasses import replace
from fractions import Fraction
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange_integration import phase_arc_geometry as g,phase_lineage as l
from experiments.knowledge_core_unification.goa_orange_integration_review.test_phase_arc_review import F,arc_oracle,weighted_range,check_contains

def expression(scope,atoms,coefficients):
    e=scope.identity()
    for atom,k in zip(atoms,coefficients,strict=True):
        for _ in range(abs(int(k))):
            e=scope.bind(e,atom,inverse=bool(k<0))
    return e

def test_independent_signed_expression_oracle_shared_repeated_atoms():
    rng=np.random.default_rng(41104);n=0
    for d in (1,32,128,256):
        for k in range(10):
            p=rng.uniform(-1e6,1e6,(6,d));r=rng.choice([0.,1e-14,.001,.1,.25,.5],size=(6,d));weights=10**rng.uniform(-180,6,d);weights[0]=1.
            scope=l.PhaseBindingScope('local-basis',d)
            atoms=[scope.atom(scope.observe(g.PhaseArcs(pp,rr,2*d),'same-label'))for pp,rr in zip(p,r)]
            # Independent signed coefficients, some exact same-atom cancellation.
            a=rng.integers(-2,3,6);b=rng.integers(-2,3,6);b[:2]=a[:2]
            x=expression(scope,atoms,a);y=expression(scope,atoms,b)
            result=scope.resonance(x,y,weights=weights);diff=a-b
            bounds=[]
            for j in range(d):
                center=sum(int(q)*F(p[i,j])for i,q in enumerate(diff))
                radius=min(F(.5),sum(abs(int(q))*F(r[i,j])for i,q in enumerate(diff)))
                bounds.append(arc_oracle(center,radius))
            check_contains(result,*weighted_range(bounds,weights));n+=d
            assert not x.execution_permitted and not result.execution_permitted
            same=scope.evaluate(scope.bind(x,x,inverse=True))
            assert same.logical_bits==0 and (same.center==0).all()and(same.radius==0).all()
    assert n==4170

def test_lineage_same_atom_unknown_context_vs_distinct_same_code_and_public_caps():
    d=32;scope=l.PhaseBindingScope('basis-A',d,max_atoms=4,max_expressions=64)
    ctx=g.phase_cell([np.nan]*d,[0]*d);ctx_token=scope.observe(ctx,'context')
    c1=scope.atom(ctx_token);c2=scope.atom(ctx_token)
    a=scope.atom(scope.observe(g.phase_cell([.25]*d,[8]*d),'a'))
    b=scope.atom(scope.observe(g.exact_phase([.25]*d),'b'))
    # Same genuinely shared atom cancels even with complete phase uncertainty;
    # no individual unknown value was reconstructed.
    x=scope.bind(scope.bind(a,c1),c1);y=scope.bind(scope.bind(b,c2),c2)
    yes=scope.resonance(x,y);assert yes.lower>.99
    c3=scope.atom(scope.observe(ctx,'context'))
    z=scope.bind(scope.bind(b,c3),c3);no=scope.resonance(x,z)
    assert no.lower==-1 and no.upper==1
    assert scope.evaluate(c1).radius[0]==.5 and scope.evaluate(c3).radius[0]==.5
    with pytest.raises(ValueError):scope.observe(ctx,'over-cap')
    for prop,val in (('basis','basis-B'),('planes',1),('max_atoms',5),('max_expressions',100)):
        with pytest.raises((AttributeError,ValueError)):setattr(scope,prop,val)
    assert scope.basis=='basis-A'and scope.planes==d and scope.max_atoms==4 and scope.max_expressions==64
    with pytest.raises(ValueError):scope.atom(replace(ctx_token))
    with pytest.raises(ValueError):scope.evaluate(replace(c1,basis='basis-B'))
    with pytest.raises(ValueError):scope.evaluate(l.PhaseBindingScope('basis-A',d).identity())
    with pytest.raises(ValueError):scope.bind(a,l.PhaseBindingScope('basis-B',d).identity())
    # Public same numeric exact geometries remain independently issued even
    # when zero physical radius; only token identity enables cancellation.
    assert g.bind_arcs(ctx,ctx,inverse=True).radius[0]==.5
    s=l.PhaseBindingScope('cap',1,max_atoms=2,max_expressions=64)
    x=s.atom(s.observe(g.exact_phase([.1]),'a'));y=s.atom(s.observe(g.exact_phase([.2]),'b'))
    p=expression(s,(x,y),(16,16));assert p.terms==((0,16),(1,16))
    with pytest.raises(ValueError):s.bind(p,x)
    q=expression(s,(x,),(-1,))
    with pytest.raises(ValueError):s.resonance(p,q)
    s2=l.PhaseBindingScope('expressions',1,max_expressions=1);s2.identity()
    with pytest.raises(ValueError):s2.identity()
    # Existing PhaseArcs output logical bit cap applies after unique atom union.
    s3=l.PhaseBindingScope('bits',256)
    high=g.phase_cell(np.zeros(256),[16]*256)
    a,b,c=(s3.atom(s3.observe(high,str(i)))for i in range(3));z=s3.bind(s3.bind(a,b),c)
    with pytest.raises(ValueError):s3.evaluate(z)
