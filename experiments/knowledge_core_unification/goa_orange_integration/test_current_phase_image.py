from dataclasses import replace
import numpy as np
from .current_phase_image import PhaseBasis,phase_image,shared_phase_difference,independent_phase_difference,issue_current_phase_pair,verify_current_phase_pair
from .triangular_facet_geometry import triangular_envelope
from ..goa_orange.cross_space import _SIMPLEX
from .test_observed_ball_atlas import setup
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode

def test_independent_and_shared_contain_full_phase_at_extreme_boundary():
    rng=np.random.default_rng(25701)
    for d in (1,9,24,64):
        p=rng.dirichlet([1,1,1],size=d);p[0]*=1-5e-11
        A=rng.normal(size=(32,2*d))*10**rng.uniform(-4,2);B=A+rng.normal(size=A.shape)*.001
        a=PhaseBasis(A,np.zeros(32));b=PhaseBasis(B,np.full(32,.1))
        cell=triangular_envelope(p,np.full(d,3));x=(p@_SIMPLEX).ravel()
        aa=phase_image(cell,a);bb=phase_image(cell,b);s=shared_phase_difference(cell,a,b);i=independent_phase_difference(aa,bb)
        truth=a.matrix@x+a.bias-b.matrix@x-b.bias
        assert (s.lo<=truth).all()and(s.hi>=truth).all()and(i.lo<=truth).all()and(i.hi>=truth).all()
        assert np.mean(s.hi-s.lo)<np.mean(i.hi-i.lo)
        assert not a.matrix.flags.writeable

def test_actual_current_source_basis_cell_and_cold_revision():
    b,z,r=setup();ns=b._owner.namespace;raw=b.dumps();rng=np.random.default_rng(25703)
    A=rng.normal(size=(32,4));a=PhaseBasis(A,np.zeros(32));bb=PhaseBasis(A+.01,np.zeros(32))
    kw=dict(namespace=ns,spec=z,request=r[0],basis_a=a,basis_b=bb,depths=(3,3),ratio=(1,2))
    x=issue_current_phase_pair(b,**kw)
    assert x.source_calls==1 and x.logical_bits==12 and not x.execution_permitted and x.shared_score[1]-x.shared_score[0]<x.independent_score[1]-x.independent_score[0]
    assert verify_current_phase_pair(KnowledgeBody.loads(raw),namespace=ns,spec=z,request=r[0],basis_a=a,basis_b=bb,receipt=x)==x
    assert b.dumps()==raw
    assert issue_current_phase_pair(b,**dict(kw,request=r[4],missing='refuse'))is None
    free=issue_current_phase_pair(b,**dict(kw,request=r[4]));assert free.actual_depths==(0,3)
    assert verify_current_phase_pair(b,namespace=ns,spec=z,request=r[0],basis_a=a,basis_b=bb,receipt=replace(x,shared_score=(0.,1.)))is None
    changed=PhaseBasis(A+.02,np.zeros(32))
    assert verify_current_phase_pair(b,namespace=ns,spec=z,request=r[0],basis_a=a,basis_b=changed,receipt=x)is None
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    y=issue_current_phase_pair(b,**kw)
    assert y.cell_packet==x.cell_packet and y.binding_sha!=x.binding_sha
    assert verify_current_phase_pair(b,namespace=ns,spec=z,request=r[0],basis_a=a,basis_b=bb,receipt=x)is None

def test_requested_precision_and_missing_policy_are_distinct_from_actual_cell():
    b,z,r=setup();ns=b._owner.namespace;a=PhaseBasis(np.ones((4,4)),np.zeros(4))
    kw=dict(namespace=ns,spec=z,request=r[4],basis_a=a,basis_b=a)
    x=issue_current_phase_pair(b,**kw,depths=(3,3),missing='free')
    y=issue_current_phase_pair(b,**kw,depths=(0,3),missing='refuse')
    assert x.cell_packet==y.cell_packet and x.requested_depths!=(y.requested_depths)and x.binding_sha!=y.binding_sha
    assert verify_current_phase_pair(b,**kw,receipt=x)==x
    assert verify_current_phase_pair(b,**kw,receipt=y)==y
