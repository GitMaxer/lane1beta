"""Independent G72 shared-source progressive transcript receiver boundary."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,Frame
from experiments.knowledge_core_unification.hkb.contract import Query,encode,decode
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet
from experiments.knowledge_core_unification.goa_orange_integration import progressive_facet_wire as g
from experiments.knowledge_core_unification.goa_orange_integration import quantized_facet_wire as q
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_ball_atlas import setup

def unpack(wire):
    n=int.from_bytes(wire[4:8],'big');offset=9+n;prefixes=[]
    for _ in range(wire[8]):
        size=int.from_bytes(wire[offset:offset+2],'big');offset+=2
        prefixes.append(wire[offset:offset+size]);offset+=size
    assert offset==len(wire)
    return wire[9:9+n],prefixes

def pack(meta,prefixes):
    return b'GQS1'+len(meta).to_bytes(4,'big')+bytes([len(prefixes)])+meta+b''.join(len(p).to_bytes(2,'big')+p for p in prefixes)

def test_maximal_asymmetric_nested_inventory_actual_source_and_revision(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;before=b.dumps();stock=KnowledgeBody.read
    reads=[];serial=[];fw=Frame.wire
    def counted(owner,p,*a,**kw):
        f=stock(owner,p,*a,**kw);reads.append((owner,p,f));return f
    def serialized(self,*a,**kw):
        serial.append(self);return fw(self,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',counted);monkeypatch.setattr(Frame,'wire',serialized)
    levels=tuple((i//2,(i+1)//2)for i in range(1,17))
    assert len(levels)==16 and levels[-1]==(8,8)
    def issue(owner=b,req=r[0],spec=s,lv=levels,namespace=ns):
        return g.issue_progressive_receipt(owner,namespace=namespace,spec=spec,request=req,levels=lv)
    def verify(w,owner=b,req=r[0],spec=s,namespace=ns):
        return g.verify_progressive_receipt(owner,namespace=namespace,spec=spec,request=req,wire=w)
    separate=tuple(q.issue_current_precision(b,namespace=ns,spec=s,request=r[0],bits=k)for k in levels)
    stock_ser=len(serial);assert len(reads)==16;serial.clear();reads.clear()
    a=issue();assert a.receipts==separate and len(reads)==1
    progressive_ser=len(serial)
    assert a.source_calls==1 and not a.execution_permitted and len(a.wire)<a.repeated_whole_wire_bytes
    owner,p,f=reads[0];query=Query.parse(p);o=query.orientations[0]
    proof=a.receipts[0].source
    assert owner is b and (proof.frame_sha,proof.pins,proof.role)==(sha256(fw(f)).hexdigest(),f.pins,(query.scope,query.context,query.time,o.predicate,o.from_role,o.identity,o.to_role))
    assert all(x.source==proof and x.source_bytes==len(p)+len(fw(f)) and not x.execution_permitted for x in a.receipts)
    assert a.source_bytes==len(p)+len(fw(f)) and a.repeated_whole_wire_bytes==sum(len(q.receipt_wire(x))for x in separate)
    assert b.dumps()==before
    print('actual Frame.wire serializations independent/progressive',stock_ser,progressive_ser)
    clone=KnowledgeBody.loads(before);reads.clear();env,out=verify(a.wire,clone)
    assert out==a and clone._owner is not b._owner and len(reads)==1 and reads[0][0]is clone
    for prior,nxt in zip(env,env[1:]):
        assert np.all(nxt.lo>=prior.lo) and np.all(nxt.hi<=prior.hi)
    # Valid different numeric prefix or source proof cannot pass canonical reissue.
    meta,packets=unpack(a.wire)
    changed=list(packets);changed[0]=q.encode_precision(np.array([[0,1,0],[1,0,0.]]),(0,1))
    assert changed[0]!=packets[0]
    reads.clear();assert verify(pack(meta,changed))is None and len(reads)==1
    reads.clear();assert verify(pack(meta+b' ',packets))is None and len(reads)==1
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n')
    assert issue(req=alias)==a and verify(a.wire,req=alias)[1]==a
    reads.clear();assert verify(a.wire,namespace='foreign')is None and not reads
    assert verify(a.wire,req=replace(r[0],identity=r[1].identity))is None
    rev=packet('target','src:a',reverse=True)
    assert verify(a.wire,req=replace(r[0],packet=rev),spec=replace(s,packets=(*s.packets,rev)))is None
    # Change unrequested unrelated source only.
    unrelated=next(o for op,o in decode(before)['actions']if op=='write'and o['left']=='src:q')
    b.write(encode(dict(unrelated,revision=1)),expected_prior=0)
    assert issue()==a and verify(a.wire)[1]==a
    obs=next(o for op,o in decode(before)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0);new=issue()
    assert tuple(x.precision for x in new.receipts)==tuple(x.precision for x in a.receipts)
    assert new.wire!=a.wire and all(x.source!=y.source for x,y in zip(new.receipts,a.receipts))
    assert verify(a.wire)is None and verify(new.wire)[1]==new and verify(a.wire,clone)[1]==a
    b.revoke(b.read(r[0].packet).pins[0]);assert verify(new.wire)is None
    assert issue(req=r[4],lv=((0,1),(0,8))).receipts[-1].logical_bits==24
    assert issue(req=r[4],lv=((0,1),(1,8)))is None

def test_invalid_prefix_order_caps_and_malformed_wire_preflight(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;levels=((0,0),(0,1),(1,1),(1,3))
    a=g.issue_progressive_receipt(b,namespace=ns,spec=s,request=r[0],levels=levels);meta,packets=unpack(a.wire)
    def forbidden(*a,**kw):raise AssertionError('malformed transcript attempted source read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    def verify(w,req=r[0],spec=s):return g.verify_progressive_receipt(b,namespace=ns,spec=spec,request=req,wire=w)
    invalid=[a.wire+b'\0',a.wire[:-1],bytearray(a.wire),b'NEG1'+a.wire[4:],a.wire[:4]+(0).to_bytes(4,'big')+a.wire[8:],a.wire[:4]+((128<<10)+1).to_bytes(4,'big')+a.wire[8:],a.wire[:8]+bytes([0])+a.wire[9:],a.wire[:8]+bytes([17])+a.wire[9:],
        pack(meta,(packets[1],packets[0])),pack(meta,(packets[1],packets[1])),pack(meta,(packets[1],b'GQ1\x00\x00')),pack(meta,(packets[1],b'GQ1\x01\x10\x00')),pack(meta,(packets[0],b'x'*229)),pack(meta,(packets[0],b'x'*4))]
    for w in invalid:
        with pytest.raises(ValueError):verify(w)
    invalid_levels=((),((0,0),)*17,((0,0),(0,0)),((2,0),(1,1)),((0.,1.),),((True,False),),((0,9),),((0,-1),),((1,)*65,))
    for lv in invalid_levels:
        with pytest.raises(ValueError):g.issue_progressive_receipt(b,namespace=ns,spec=s,request=r[0],levels=lv)
    for pp in (packet('target','src:a',time=2),packet('target','src:a',scope='other')):
        with pytest.raises(ValueError):verify(a.wire,replace(r[0],packet=pp),replace(s,packets=(*s.packets,pp)))
