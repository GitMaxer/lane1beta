"""Independent G85/G86 affine simplex support and current source policy."""
from dataclasses import replace
from hashlib import sha256
from fractions import Fraction
from itertools import product
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.cross_space import _SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet
from experiments.knowledge_core_unification.goa_orange_integration import current_phase_image as g,current_phase_image_wire as w,triangular_facet_wire as tw
from experiments.knowledge_core_unification.goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from experiments.knowledge_core_unification.goa_orange_integration.phase_fractional_geometry import LiftedPhaseCell
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_ball_atlas import setup
from experiments.knowledge_core_unification.goa_orange_integration_review.test_triangular_facet_review import vertices
from experiments.knowledge_core_unification.goa_orange_integration_review.test_phase_arc_review import F,cosine
from experiments.knowledge_core_unification.goa_orange_integration_review.test_observed_ball_review import values


def extrema(cell,A,bias):
    independent=[vertices(d,k)for d,k in zip(cell.depths,cell.codes,strict=True)]
    V=np.stack([np.stack([A[:,2*j:2*j+2]@(u@_SIMPLEX)for u in vv],axis=1)for j,vv in enumerate(independent)])
    return V.min(-1).sum(0)+bias,V.max(-1).sum(0)+bias


def test_independent_affine_support_large_cancellation_and_near_simplex():
    rng=np.random.default_rng(42103);n=0
    for d in (1,9,24,64):
        for k in range(10):
            p=rng.dirichlet([.25,.5,1.3],d);p[0]*=1-5e-11
            m=(1,16,128,256)[k%4];A=rng.uniform(-900,900,(m,2*d));bias=rng.uniform(-900,900,m)
            if k%3==0:
                B=np.nextafter(A,np.inf);other=np.nextafter(bias,np.inf)
            elif k%3==1:
                B=A.copy();other=bias.copy()
            else:
                B=A+rng.uniform(-.001,.001,A.shape);other=bias+rng.uniform(-.001,.001,m)
            a=g.PhaseBasis(A,bias);b=g.PhaseBasis(B,other);cell=triangular_envelope(p,rng.integers(0,17,d),engine='vectorized')
            ia=g.phase_image(cell,a);ib=g.phase_image(cell,b);s=g.shared_phase_difference(cell,a,b);i=g.independent_phase_difference(ia,ib,shared_storage=True)
            for out,X,Y in ((ia,A,bias),(ib,B,other),(s,A-B,bias-other)):
                lo,hi=extrema(cell,X,Y)
                assert np.all(out.lo<=lo+1e-12)and np.all(out.hi>=hi-1e-12)
            x=(p@_SIMPLEX).ravel();av=A@x+bias;bv=B@x+other;diff=av-bv
            for out,truth in ((ia,av),(ib,bv),(s,diff),(i,diff)):
                assert np.all(out.lo<=truth)and np.all(out.hi>=truth)and not out.execution_permitted
            # Shared subtraction narrower for correlated near-identical bases,
            # except trivially identical point cells within arithmetic pad.
            assert np.mean(s.hi-s.lo)<=np.mean(i.hi-i.lo)+1e-9
            assert g.independent_phase_difference(ia,ib).logical_bits==ia.logical_bits+ib.logical_bits
            assert i.logical_bits==cell.logical_bits
            n+=m
    assert n==3276
    # True cancellation of large raw projected values, tiny represented difference.
    p=np.array([[1/3]*3,[1-5e-11,0,0.]])
    A=np.array([[999.,999.,999.,-999.]])
    a=g.PhaseBasis(A,np.array([1000.]));b=g.PhaseBasis(np.nextafter(A,np.inf)-np.array([[1e-9,1e-9,1e-9,0.]]),np.array([1000.]))
    # Ensure fixed coefficient bound exactly when nextafter would exceed 1000.
    e=triangular_envelope(p,(16,16));s=g.shared_phase_difference(e,a,b);x=(p@_SIMPLEX).ravel();true=(a.matrix@x+a.bias)-(b.matrix@x+b.bias)
    assert s.lo[0]<=true[0]<=s.hi[0]
    with pytest.raises(ValueError):g.PhaseBasis([[1001.,0.]], [0.])
    with pytest.raises(ValueError):g.PhaseBasis(np.ones((257,2)),np.zeros(257))
    with pytest.raises(ValueError):g.PhaseBasis(np.ones((1,3)),[0.])
    with pytest.raises(ValueError):g.independent_phase_difference(LiftedPhaseCell([0.],[1.],8192),LiftedPhaseCell([0.],[1.],8192))


def test_actual_source_binding_policy_full_numeric_and_compact_reissue(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;before=b.dumps();rng=np.random.default_rng(42105)
    A=rng.uniform(-900,900,(32,4));bias=rng.uniform(-500,500,32)
    a=g.PhaseBasis(A,bias);bb=g.PhaseBasis(A+1e-4,bias+.1)
    stock=KnowledgeBody.read;reads=[]
    def count(owner,p,*args,**kwargs):
        f=stock(owner,p,*args,**kwargs);reads.append((owner,p,f));return f
    monkeypatch.setattr(KnowledgeBody,'read',count)
    kw=dict(namespace=ns,spec=s,request=r[4],basis_a=a,basis_b=bb)
    def issue(owner=b,depths=(3,16),missing='free',ratio=(2,4),**alt):
        return g.issue_current_phase_pair(owner,**dict(kw,**alt),depths=depths,missing=missing,ratio=ratio)
    def verify(wire,owner=b,expected=(3,16),missing='free',ratio=(1,2),**alt):
        return w.verify_phase_pair_wire(owner,**dict(kw,**alt),wire=wire,expected_ratio=ratio,expected_depths=expected,expected_missing=missing)
    x=issue();assert x.requested_depths==(3,16)and x.actual_depths==(0,16)and x.missing_policy=='free'and x.ratio==(1,2)
    assert x.logical_bits==32 and x.source_calls==1 and len(reads)==1 and not x.execution_permitted
    owner,p,f=reads[0];q=Query.parse(p);o=q.orientations[0]
    assert owner is b and (x.source.frame_sha,x.source.pins,x.source.role)==(sha256(f.wire()).hexdigest(),f.pins,(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role))
    assert x.query_sha==sha256(p).hexdigest() and x.source_bytes==len(p)+len(f.wire())
    binding=sha256(encode(dict(version='goa.current-phase-pair.v1',scope=x.scope_sha,query=x.query_sha,anchor=x.anchor,identity=x.identity,frame=x.source.frame_sha,
        basis_a=a.digest,basis_b=bb.digest,ratio=x.ratio,requested_depths=x.requested_depths,missing=x.missing_policy,wire=x.cell_packet.hex(),
        a=x.a_bounds,b=x.b_bounds,independent=x.independent_lift,shared=x.shared_lift,independent_score=x.independent_score,shared_score=x.shared_score))).hexdigest()
    assert binding==x.binding_sha
    # Independent actual unknown facet completions (not imputed centroid).
    p=values(b,s,r[4]);checked=0
    for u,v in product(range(9),repeat=2):
        if u+v>8:continue
        point=p.copy();point[0]=[u/8,v/8,(8-u-v)/8];z=(point@_SIMPLEX).ravel()
        va=A@z+bias;vb=bb.matrix@z+bb.bias;d=va-vb
        for interval,true in ((x.a_bounds,va),(x.b_bounds,vb),(x.independent_lift,d),(x.shared_lift,d)):
            assert np.all(np.asarray(interval[0])<=true)and np.all(np.asarray(interval[1])>=true)
        true=np.mean([cosine(F(y)*Fraction(1,2))for y in d])
        assert x.shared_score[0]<=true<=x.shared_score[1] and x.independent_score[0]<=true<=x.independent_score[1]
        checked+=1
    assert checked==45
    wire=w.phase_pair_wire(x);cold=KnowledgeBody.loads(before);reads.clear()
    assert verify(wire,cold)==x and len(reads)==1 and reads[0][0]is cold
    assert g.verify_current_phase_pair(b,**kw,receipt=x)==x
    # No high precision promised on missing source; requested policy now distinct.
    assert issue(missing='refuse')is None
    precise=issue(depths=(0,16),missing='refuse')
    assert precise.cell_packet==x.cell_packet and precise.requested_depths!=x.requested_depths and precise.binding_sha!=x.binding_sha
    assert verify(wire,expected=(0,16),missing='refuse')is None
    assert verify(wire,missing='refuse')is None
    assert g.verify_current_phase_pair(b,**kw,receipt=replace(x,requested_depths=(0,16)))is None
    assert g.verify_current_phase_pair(b,**kw,receipt=replace(x,missing_policy='refuse'))is None
    # Compact wire omits reconstructed numeric arrays; verifier independently
    # regenerates them. Full typed receipt comparison refuses modified arrays.
    altered=replace(x,shared_score=(-1.,1.))
    assert w.phase_pair_wire(altered)==wire
    assert g.verify_current_phase_pair(b,**kw,receipt=altered)is None and verify(wire)==x
    e=tw.decode_triangle_wire(x.cell_packet)
    forged=replace(x,cell_packet=tw.encode_triangle_wire(TriangleEnvelope(e.depths,(0,(e.codes[1]+1)%(4**e.depths[1])))))
    assert verify(w.phase_pair_wire(forged))is None
    bad=bytearray(wire);bad[14]^=1;assert verify(bytes(bad))is None
    assert verify(wire,basis_b=g.PhaseBasis(A+.1,bias))is None
    assert verify(wire,request=replace(r[4],anchor=r[0].anchor))is None
    alias=replace(r[4],packet=b' '+r[4].packet+b'\n')
    assert issue(request=alias)==x and verify(wire,request=alias)==x
    reads.clear();assert verify(wire,namespace='foreign')is None and not reads
    obs=next(o for op,o in decode(before)['actions']if op=='write'and o['left']=='src:partial')
    b.write(encode(dict(obs,revision=1)),expected_prior=0);new=issue()
    assert new.cell_packet==x.cell_packet and new.a_bounds==x.a_bounds and new.binding_sha!=x.binding_sha
    assert verify(wire)is None and verify(w.phase_pair_wire(new))==new and verify(wire,cold)==x
    b.revoke(b.read(r[4].packet).pins[0]);assert verify(w.phase_pair_wire(new))is None
    assert b.dumps()!=before
    def forbidden(*a,**kw):raise AssertionError('malformed current image attempted source read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    for malformed in (wire+b'\0',wire[:-1],bytearray(wire),wire[:4]+((128<<10)+1).to_bytes(4,'big')+wire[8:],wire[:8]+bytes((18,4))+wire[10:],wire[:8]+bytes((17,0))+wire[10:]):
        with pytest.raises(ValueError):verify(malformed)
    with pytest.raises(ValueError):verify(wire,ratio=(3,2))
    with pytest.raises(ValueError):verify(wire,expected=(1,17))
    for pp in (packet('target','src:partial',time=2),packet('target','src:partial',scope='other')):
        with pytest.raises(ValueError):verify(wire,request=replace(r[4],packet=pp),spec=replace(s,packets=(*s.packets,pp)))

def test_phase_containers_do_not_compare_only_logical_bit_count():
    from experiments.knowledge_core_unification.goa_orange_integration.phase_arc_geometry import phase_cell
    from experiments.knowledge_core_unification.goa_orange_integration.phase_fractional_geometry import fractional_wrapped_branches,lifted_phase_cell
    a=phase_cell([0.],[8]);b=phase_cell([.5],[8])
    assert a!=b and a.logical_bits==b.logical_bits
    assert fractional_wrapped_branches(a,1,2)!=fractional_wrapped_branches(b,1,2)
    assert lifted_phase_cell([0.],8,4)!=lifted_phase_cell([.5],8,4)
