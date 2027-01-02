from dataclasses import replace
import numpy as np
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from .test_observed_ball_atlas import setup
from .current_phase_image import PhaseBasis,issue_current_phase_pair
from .current_phase_image_wire import phase_pair_wire,verify_phase_pair_wire,phase_pair_numeric_bytes,full_phase_pair_json
from .triangular_facet_wire import decode_triangle_wire,encode_triangle_wire
from .triangular_facet_geometry import TriangleEnvelope

def test_exact_current_cold_wire_and_mutations():
    b,z,r=setup();ns=b._owner.namespace;raw=b.dumps();rng=np.random.default_rng(25801)
    A=rng.normal(size=(32,4));a=PhaseBasis(A,np.zeros(32));bb=PhaseBasis(A+.01,np.zeros(32))
    kw=dict(namespace=ns,spec=z,request=r[0],basis_a=a,basis_b=bb)
    x=issue_current_phase_pair(b,**kw,depths=(3,3),ratio=(3,2));wire=phase_pair_wire(x)
    assert verify_phase_pair_wire(KnowledgeBody.loads(raw),**kw,wire=wire,expected_ratio=(3,2),expected_depths=(3,3))==x
    assert phase_pair_numeric_bytes(x)==8*(8*32+4) and len(wire)<len(full_phase_pair_json(x))
    bad=bytearray(wire);bad[14]^=1
    assert verify_phase_pair_wire(b,**kw,wire=bytes(bad),expected_ratio=(3,2),expected_depths=(3,3))is None
    with pytest.raises(ValueError):verify_phase_pair_wire(b,**kw,wire=wire,expected_ratio=(1,2),expected_depths=(3,3))
    e=decode_triangle_wire(x.cell_packet);alt=TriangleEnvelope(e.depths,((e.codes[0]+1)%64,e.codes[1]))
    forged=phase_pair_wire(replace(x,cell_packet=encode_triangle_wire(alt)))
    assert verify_phase_pair_wire(b,**kw,wire=forged,expected_ratio=(3,2),expected_depths=(3,3))is None
    other=PhaseBasis(A+.02,np.zeros(32))
    assert verify_phase_pair_wire(b,**dict(kw,basis_b=other),wire=wire,expected_ratio=(3,2),expected_depths=(3,3))is None
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert verify_phase_pair_wire(b,**kw,wire=wire,expected_ratio=(3,2),expected_depths=(3,3))is None

def test_wire_rejects_altered_requested_policy_even_same_actual_cell():
    b,z,r=setup();ns=b._owner.namespace;a=PhaseBasis(np.ones((4,4)),np.zeros(4))
    kw=dict(namespace=ns,spec=z,request=r[4],basis_a=a,basis_b=a)
    x=issue_current_phase_pair(b,**kw,depths=(3,3),missing='free')
    w=phase_pair_wire(x)
    assert verify_phase_pair_wire(b,**kw,wire=w,expected_ratio=(1,1),expected_depths=(3,3))==x
    assert verify_phase_pair_wire(b,**kw,wire=w,expected_ratio=(1,1),expected_depths=(0,3),expected_missing='refuse')is None
