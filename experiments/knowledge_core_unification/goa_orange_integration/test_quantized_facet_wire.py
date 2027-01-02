from dataclasses import replace
import numpy as np
import pytest
from .quantized_facet_wire import encode_precision,decode_precision,issue_current_precision,verify_current_precision
from .interval_facet_geometry import quantized_envelope
from .test_observed_ball_atlas import setup

def test_exact_canonical_quantization_intervals_and_sizes():
    rng=np.random.default_rng(24201)
    for d in (1,2,9,24,64):
        for _ in range(12):
            p=rng.dirichlet([1,1,1],size=d);k=rng.integers(0,9,size=d)
            wire=encode_precision(p,k);got,bits=decode_precision(wire);ref=quantized_envelope(p,k)
            assert bits==tuple(k) and np.array_equal(got.lo,ref.lo)and np.array_equal(got.hi,ref.hi)
            assert len(wire)==4+(d+1)//2+(3*sum(k)+7)//8
            for bad in (wire+b'\0',wire[:-1],b'BAD'+wire[3:]):
                with pytest.raises(ValueError):decode_precision(bad)
    wire=encode_precision(np.eye(3)[:1],[1])
    with pytest.raises(ValueError):decode_precision(wire[:-1]+bytes([wire[-1]|1]))
    with pytest.raises(ValueError):decode_precision(wire[:4]+bytes([wire[4]|1])+wire[5:])

def test_source_current_cold_receipt_and_absent_facet():
    b,z,r=setup();ns=b._owner.namespace;before=b.dumps()
    a=issue_current_precision(b,namespace=ns,spec=z,request=r[0],bits=(4,4))
    assert a.logical_bits==24 and a.coordinate_wire_bytes==8 and a.source_calls==1 and not a.execution_permitted
    e,now=verify_current_precision(b,namespace=ns,spec=z,request=r[0],receipt=a)
    assert a==now and b.dumps()==before
    assert issue_current_precision(b,namespace=ns,spec=z,request=r[4],bits=(1,1))is None
    part=issue_current_precision(b,namespace=ns,spec=z,request=r[4],bits=(0,4))
    assert part.logical_bits==12
    assert verify_current_precision(b,namespace=ns,spec=z,request=r[0],receipt=replace(a,binding_sha='0'*64))is None
    b.revoke(b.read(r[3].packet).pins[0])
    assert verify_current_precision(b,namespace=ns,spec=z,request=r[0],receipt=a)is not None
    b.revoke(b.read(r[0].packet).pins[0])
    assert verify_current_precision(b,namespace=ns,spec=z,request=r[0],receipt=a)is None

def test_same_value_source_revision_and_cold_clone():
    from ..hkb.body import KnowledgeBody
    from ..hkb.contract import decode,encode
    b,z,r=setup();ns=b._owner.namespace;raw=b.dumps()
    a=issue_current_precision(b,namespace=ns,spec=z,request=r[0],bits=(4,4))
    clone=KnowledgeBody.loads(raw)
    assert verify_current_precision(clone,namespace=ns,spec=z,request=r[0],receipt=a)is not None
    alias=replace(r[0],packet=b' '+r[0].packet+b' ')
    assert issue_current_precision(b,namespace=ns,spec=z,request=alias,bits=(4,4))==a
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=issue_current_precision(b,namespace=ns,spec=z,request=r[0],bits=(4,4))
    assert fresh.precision==a.precision and fresh.source!=a.source and fresh.binding_sha!=a.binding_sha
    assert verify_current_precision(b,namespace=ns,spec=z,request=r[0],receipt=a)is None
    assert verify_current_precision(b,namespace=ns,spec=z,request=r[0],receipt=fresh)is not None

def test_canonical_receiver_wire_ignores_forged_provenance():
    from .quantized_facet_wire import receipt_wire,verify_current_precision_wire
    from ..hkb.body import KnowledgeBody
    b,z,r=setup();ns=b._owner.namespace;a=issue_current_precision(b,namespace=ns,spec=z,request=r[0],bits=(4,4))
    wire=receipt_wire(a);clone=KnowledgeBody.loads(b.dumps())
    assert verify_current_precision_wire(clone,namespace=ns,spec=z,request=r[0],wire=wire)[1]==a
    forged=bytearray(wire);forged[12]^=1
    assert verify_current_precision_wire(b,namespace=ns,spec=z,request=r[0],wire=bytes(forged))is None
    with pytest.raises(ValueError):verify_current_precision_wire(b,namespace=ns,spec=z,request=r[0],wire=wire+b'\0')
