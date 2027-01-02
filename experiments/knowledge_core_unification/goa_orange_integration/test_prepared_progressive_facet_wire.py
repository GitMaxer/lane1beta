"""Exact prepared vs reference progressive current receipt parity."""
from dataclasses import replace
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,Frame
from experiments.knowledge_core_unification.hkb.contract import encode,decode
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_ball_atlas import setup
from experiments.knowledge_core_unification.goa_orange_integration import prepared_progressive_facet_wire as prepared
from experiments.knowledge_core_unification.goa_orange_integration.progressive_facet_wire import issue_progressive_receipt,verify_progressive_receipt
from experiments.knowledge_core_unification.goa_orange_integration.quantized_facet_wire import issue_current_precision,receipt_wire


def inventory(d,count):
    left=d//2
    return tuple((i//2,)*left+((i+1)//2,)*(d-left)for i in range(1,count+1))


def test_exact_preparation_one_read_one_frame_wire_and_one_field(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;before=b.dumps()
    lv=inventory(2,16);kw=dict(namespace=ns,spec=s,request=r[0])
    independent=tuple(issue_current_precision(b,**kw,bits=k)for k in lv)
    reads=[];serial=[];fields=[];stock_read=KnowledgeBody.read;stock_wire=Frame.wire;stock_field=prepared._field
    def read(owner,*a,**k):
        f=stock_read(owner,*a,**k);reads.append((owner,f));return f
    def wire(frame,*a,**k):serial.append(frame);return stock_wire(frame,*a,**k)
    def field(frame,*a,**k):fields.append(frame);return stock_field(frame,*a,**k)
    monkeypatch.setattr(KnowledgeBody,'read',read);monkeypatch.setattr(Frame,'wire',wire);monkeypatch.setattr(prepared,'_field',field)
    reference=issue_progressive_receipt(b,**kw,levels=lv)
    old=len(serial);assert len(reads)==1
    serial.clear();reads.clear()
    actual=prepared.issue_prepared_progressive_receipt(b,**kw,levels=lv)
    assert actual==reference and actual.receipts==independent
    assert len(serial)==len(reads)==len(fields)==1 and serial[0]is fields[0]is reads[0][1]
    assert actual.source_bytes==reference.source_bytes and actual.repeated_whole_wire_bytes==sum(len(receipt_wire(q))for q in independent)
    cold=KnowledgeBody.loads(before);serial.clear();reads.clear();fields.clear()
    result=prepared.verify_prepared_progressive_receipt(cold,**kw,wire=reference.wire)
    assert result[1]==actual and len(serial)==len(reads)==len(fields)==1 and reads[0][0]is cold
    assert verify_progressive_receipt(b,**kw,wire=actual.wire)[1]==actual and b.dumps()==before
    print('Reference/prepared 16-level frame serializations',old,1)


def test_current_source_and_refusal_parity():
    b,s,r=setup();raw=b.dumps();ns=b._owner.namespace;lv=inventory(2,8)
    def compare(owner=b,req=r[0],spec=s,levels=lv,namespace=ns):
        kw=dict(namespace=namespace,spec=spec,request=req)
        a=issue_progressive_receipt(owner,**kw,levels=levels);p=prepared.issue_prepared_progressive_receipt(owner,**kw,levels=levels)
        assert a==p
        if a is not None:
            v=prepared.verify_prepared_progressive_receipt(owner,**kw,wire=a.wire)
            assert v[1]==a and all(not x.execution_permitted for x in a.receipts)
        return a
    a=compare();clone=KnowledgeBody.loads(raw)
    assert compare(owner=clone)==a
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n')
    assert compare(req=alias)==a
    assert compare(req=replace(r[0],anchor=r[1].anchor))is None
    assert compare(namespace='foreign')is None
    assert compare(req=r[4],levels=((0,0),(0,8))).receipts[-1].logical_bits==24
    assert compare(req=r[4],levels=((0,0),(1,8)))is None
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=compare()
    assert fresh.wire!=a.wire and all(x.precision==y.precision and x.source!=y.source for x,y in zip(fresh.receipts,a.receipts))
    kw=dict(namespace=ns,spec=s,request=r[0])
    assert prepared.verify_prepared_progressive_receipt(b,**kw,wire=a.wire)is None
    assert prepared.verify_prepared_progressive_receipt(clone,**kw,wire=a.wire)[1]==a
    bad=bytearray(fresh.wire);bad[14]^=1
    assert prepared.verify_prepared_progressive_receipt(b,**kw,wire=bytes(bad))is None
    b.revoke(b.read(r[0].packet).pins[0]);assert compare()is None


def test_prepared_invalid_caps_before_any_read(monkeypatch):
    b,s,r=setup();kw=dict(namespace=b._owner.namespace,spec=s,request=r[0])
    lv=inventory(2,4);a=issue_progressive_receipt(b,**kw,levels=lv)
    def forbidden(*a,**kw):raise AssertionError('invalid transcript did actual HKB read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    for levels in (((0,0),)*17,((0,0),(0,0)),((2,0),(1,1)),((0,9),),((0.,2.),),((1,)*65,)):
        with pytest.raises(ValueError):prepared.issue_prepared_progressive_receipt(b,**kw,levels=levels)
    for w in (a.wire+b'\0',a.wire[:-1],bytearray(a.wire),a.wire[:8]+bytes([17])+a.wire[9:],a.wire[:4]+((128<<10)+1).to_bytes(4,'big')+a.wire[8:]):
        with pytest.raises(ValueError):prepared.verify_prepared_progressive_receipt(b,**kw,wire=w)
    for pp in (packet('target','src:a',time=2),packet('target','src:a',scope='other')):
        with pytest.raises(ValueError):prepared.verify_prepared_progressive_receipt(b,namespace=kw['namespace'],spec=replace(s,packets=(*s.packets,pp)),request=replace(r[0],packet=pp),wire=a.wire)
