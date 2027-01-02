from dataclasses import replace
import numpy as np
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from .test_observed_ball_atlas import setup
from .triangular_facet_geometry import triangular_envelope,TriangleEnvelope
from .triangular_facet_wire import encode_triangle_wire,decode_triangle_wire,issue_current_triangle,triangle_receipt_wire,verify_current_triangle_wire,_pack

def test_canonical_uniform_mixed_and_padding():
    rng=np.random.default_rng(24601)
    for d in (1,9,24,64):
        for k in (np.full(d,3),rng.integers(0,17,size=d),np.full(d,16),np.zeros(d,dtype=int)):
            e=triangular_envelope(rng.dirichlet([1,1,1],size=d),k);wire=encode_triangle_wire(e)
            assert decode_triangle_wire(wire)==e and encode_triangle_wire(decode_triangle_wire(wire))==wire
            for bad in (wire+b'\0',wire[:-1],b'BAD'+wire[3:]):
                with pytest.raises(ValueError):decode_triangle_wire(bad)
    e=TriangleEnvelope((1,1),(0,3));w=encode_triangle_wire(e)
    bad=b'GT1'+bytes((2,255))+_pack(e.depths,(5,5))+w[5:]
    with pytest.raises(ValueError):decode_triangle_wire(bad)
    e=TriangleEnvelope((1,),(0,));w=encode_triangle_wire(e)
    with pytest.raises(ValueError):decode_triangle_wire(w[:-1]+bytes([w[-1]|1]))

def test_source_current_cold_revision_tamper_and_missing():
    b,z,r=setup();ns=b._owner.namespace;raw=b.dumps()
    a=issue_current_triangle(b,namespace=ns,spec=z,request=r[0],depths=(3,3));wire=triangle_receipt_wire(a)
    clone=KnowledgeBody.loads(raw)
    assert a.logical_bits==12 and a.coordinate_wire_bytes==7 and a.source_calls==1
    assert verify_current_triangle_wire(clone,namespace=ns,spec=z,request=r[0],wire=wire)[1]==a and b.dumps()==raw and not a.execution_permitted
    alias=replace(r[0],packet=b' '+r[0].packet+b' ')
    assert issue_current_triangle(b,namespace=ns,spec=z,request=alias,depths=(3,3))==a
    bad=bytearray(wire);bad[14]^=1
    assert verify_current_triangle_wire(b,namespace=ns,spec=z,request=r[0],wire=bytes(bad))is None
    e=decode_triangle_wire(a.packet);other=TriangleEnvelope(e.depths,((e.codes[0]+1)%64,e.codes[1]))
    forged=replace(a,packet=encode_triangle_wire(other))
    assert verify_current_triangle_wire(b,namespace=ns,spec=z,request=r[0],wire=triangle_receipt_wire(forged))is None
    assert issue_current_triangle(b,namespace=ns,spec=z,request=r[4],depths=(1,1))is None
    assert issue_current_triangle(b,namespace=ns,spec=z,request=r[4],depths=(0,1))is not None
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=issue_current_triangle(b,namespace=ns,spec=z,request=r[0],depths=(3,3))
    assert fresh.packet==a.packet and fresh.binding_sha!=a.binding_sha
    assert verify_current_triangle_wire(b,namespace=ns,spec=z,request=r[0],wire=wire)is None

def test_vectorized_identical_current_source_wire():
    b,z,r=setup();ns=b._owner.namespace
    for depth in (0,1,3,6,12,16):
        a=issue_current_triangle(b,namespace=ns,spec=z,request=r[0],depths=(depth,depth))
        v=issue_current_triangle(b,namespace=ns,spec=z,request=r[0],depths=(depth,depth),engine='vectorized')
        wire=triangle_receipt_wire(a);assert a==v and triangle_receipt_wire(v,engine='vectorized')==wire
        assert verify_current_triangle_wire(b,namespace=ns,spec=z,request=r[0],wire=wire,engine='vectorized')[1]==a
