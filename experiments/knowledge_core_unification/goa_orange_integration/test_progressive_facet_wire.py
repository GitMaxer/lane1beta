from dataclasses import replace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from .test_observed_ball_atlas import setup
from .quantized_facet_wire import issue_current_precision,receipt_wire
from .progressive_facet_wire import issue_progressive_receipt,verify_progressive_receipt

def test_same_current_prefixes_one_source_read_and_cold_clone(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;raw=b.dumps();levels=((1,1),(2,2),(4,4),(8,8))
    stock=KnowledgeBody.read;reads=[]
    def count(owner,p,*a,**kw):reads.append(owner);return stock(owner,p,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',count)
    separate=tuple(issue_current_precision(b,namespace=ns,spec=s,request=r[0],bits=k)for k in levels)
    assert len(reads)==4;reads.clear()
    a=issue_progressive_receipt(b,namespace=ns,spec=s,request=r[0],levels=levels)
    assert a.receipts==separate and len(reads)==a.source_calls==1 and a.repeated_whole_wire_bytes==sum(len(receipt_wire(x))for x in separate)
    assert len(a.wire)<a.repeated_whole_wire_bytes and not a.execution_permitted
    clone=KnowledgeBody.loads(raw);reads.clear()
    v=verify_progressive_receipt(clone,namespace=ns,spec=s,request=r[0],wire=a.wire)
    assert v[1]==a and len(reads)==1 and reads[0]is clone and b.dumps()==raw
    alias=replace(r[0],packet=b' '+r[0].packet+b' ')
    assert issue_progressive_receipt(b,namespace=ns,spec=s,request=alias,levels=levels)==a

def test_revisions_tamper_and_prefix_validation():
    b,s,r=setup();ns=b._owner.namespace;raw=b.dumps();levels=((1,1),(2,2))
    a=issue_progressive_receipt(b,namespace=ns,spec=s,request=r[0],levels=levels)
    bad=bytearray(a.wire);bad[14]^=1
    assert verify_progressive_receipt(b,namespace=ns,spec=s,request=r[0],wire=bytes(bad))is None
    with pytest.raises(ValueError):verify_progressive_receipt(b,namespace=ns,spec=s,request=r[0],wire=a.wire+b'\0')
    with pytest.raises(ValueError):issue_progressive_receipt(b,namespace=ns,spec=s,request=r[0],levels=((2,1),(1,2)))
    with pytest.raises(ValueError):issue_progressive_receipt(b,namespace=ns,spec=s,request=r[0],levels=((1,1),(1,1)))
    assert issue_progressive_receipt(b,namespace=ns,spec=s,request=r[4],levels=((0,1),(1,2)))is None
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=issue_progressive_receipt(b,namespace=ns,spec=s,request=r[0],levels=levels)
    assert tuple(x.precision for x in fresh.receipts)==tuple(x.precision for x in a.receipts) and fresh.wire!=a.wire
    assert verify_progressive_receipt(b,namespace=ns,spec=s,request=r[0],wire=a.wire)is None
