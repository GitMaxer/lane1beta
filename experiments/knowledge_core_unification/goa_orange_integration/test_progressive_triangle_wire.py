from dataclasses import replace
import numpy as np
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from .test_observed_ball_atlas import setup
from .triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from .triangular_facet_wire import issue_current_triangle,triangle_receipt_wire
from .progressive_triangle_wire import encode_triangle_prefix_stream,decode_triangle_prefix_stream,issue_progressive_triangle,verify_progressive_triangle_wire

def test_asymmetric_exact_nested_stream_and_caps():
    rng=np.random.default_rng(25001)
    for d in (1,9,24,64):
        p=rng.dirichlet([1,1,1],size=d)
        depths=np.zeros(d,dtype=int);levels=[]
        for i in range(16):
            depths=np.minimum(16,depths+1+(rng.random(d)>.8))
            if levels and tuple(depths)==levels[-1]:break
            levels.append(tuple(depths))
        ee=tuple(triangular_envelope(p,k)for k in levels);wire=encode_triangle_prefix_stream(ee)
        assert decode_triangle_prefix_stream(wire)==ee and encode_triangle_prefix_stream(decode_triangle_prefix_stream(wire))==wire
        assert all(np.array_equal(a.vertices,b.vertices)for a,b in zip(ee,decode_triangle_prefix_stream(wire)))
        for bad in (wire+b'\0',wire[:-1],b'BAD!'+wire[4:]):
            with pytest.raises(ValueError):decode_triangle_prefix_stream(bad)
    a=TriangleEnvelope((1,),(0,));b=TriangleEnvelope((2,),(15,))
    with pytest.raises(ValueError):encode_triangle_prefix_stream((a,b))

def test_current_constituents_exact_cold_and_revision(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;raw=b.dumps();levels=((1,2),(3,3),(6,9),(16,16))
    stock=KnowledgeBody.read;reads=[]
    def count(owner,p,*a,**kw):reads.append(owner);return stock(owner,p,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',count)
    sep=tuple(issue_current_triangle(b,namespace=ns,spec=s,request=r[0],depths=k)for k in levels)
    assert len(reads)==4;reads.clear()
    a=issue_progressive_triangle(b,namespace=ns,spec=s,request=r[0],levels=levels)
    assert a.receipts==sep and len(reads)==1 and a.repeated_whole_wire_bytes==sum(len(triangle_receipt_wire(x))for x in sep)
    assert len(a.wire)<a.repeated_whole_wire_bytes and not a.execution_permitted
    clone=KnowledgeBody.loads(raw);reads.clear()
    assert verify_progressive_triangle_wire(clone,namespace=ns,spec=s,request=r[0],wire=a.wire)[1]==a and len(reads)==1 and reads[0]is clone
    assert b.dumps()==raw
    alias=replace(r[0],packet=b' '+r[0].packet+b' ')
    assert issue_progressive_triangle(b,namespace=ns,spec=s,request=alias,levels=levels)==a
    bad=bytearray(a.wire);bad[14]^=1
    assert verify_progressive_triangle_wire(b,namespace=ns,spec=s,request=r[0],wire=bytes(bad))is None
    assert issue_progressive_triangle(b,namespace=ns,spec=s,request=r[4],levels=((0,1),(1,2)))is None
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=issue_progressive_triangle(b,namespace=ns,spec=s,request=r[0],levels=levels)
    assert fresh.path_stream==a.path_stream and fresh.wire!=a.wire
    assert verify_progressive_triangle_wire(b,namespace=ns,spec=s,request=r[0],wire=a.wire)is None
