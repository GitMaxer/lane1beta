"""Independent G70 wire receiver, extents and actual source lineage."""
from dataclasses import replace
from hashlib import sha256
from itertools import product
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet
from experiments.knowledge_core_unification.goa_orange_integration import quantized_facet_wire as q
from experiments.knowledge_core_unification.goa_orange_integration import interval_facet_geometry as iv
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_ball_atlas import setup


def test_independent_wire_extent_exhaustive_single_facet_and_preflight(monkeypatch):
    admitted=refused=0
    for b in (1,2,3):
        L=1<<b;nb=3*b;pad=(-nb)%8
        for a,c,d in product(range(L),repeat=3):
            payload=(((a<<b)|c)<<b)|d
            wire=b'GQ1'+bytes((1,b<<4))+(payload<<pad).to_bytes((nb+7)//8,'big')
            # Dyadic closed cell intersects the simplex iff sum bounds span 1.
            feasible=(a+c+d<=L<=a+c+d+3)
            if feasible:
                got,bits=q.decode_precision(wire);admitted+=1
                assert bits==(b,)and got.logical_bits==nb
                for j,v in enumerate((a,c,d)):
                    assert got.lo[0,j]<=v/L<=got.hi[0,j]
                    assert got.lo[0,j]<=(v+1)/L<=got.hi[0,j]
            else:
                with pytest.raises(ValueError):q.decode_precision(wire)
                refused+=1
    assert (admitted,refused)==(165,419)
    p=np.repeat(np.eye(3)[0:1],64,axis=0)
    full=q.encode_precision(p,(8,)*64);zero=q.encode_precision(p,(0,)*64)
    assert len(full)==228 and len(zero)==36 and q.decode_precision(full)[0].logical_bits==1536
    assert q.decode_precision(zero)[0].logical_bits==0
    near=np.array([[.5,.5-5e-11,0], [1.,5e-11,0], [.2,.3,.5+5e-11]])
    e,_=q.decode_precision(q.encode_precision(near,(8,8,8)))
    assert np.all(e.lo<=near) and np.all(near<=e.hi)
    # Updated G69 preflight rejects oversized coordinate inventory before code generation.
    def forbidden(*a,**kw):raise AssertionError('oversize allocated quantized levels')
    monkeypatch.setattr(iv.np,'left_shift',forbidden)
    with pytest.raises(ValueError):iv.quantized_envelope(np.full((65,3),1/3),(8,)*65)


def test_live_source_exact_receipt_and_forged_current_revision(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;before=b.dumps();read=KnowledgeBody.read;trace=[]
    def counted(owner,p,*a,**kw):f=read(owner,p,*a,**kw);trace.append((owner,p,f));return f
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    def issue(owner=b,req=r[0],spec=s,bits=(8,4),namespace=ns):
        return q.issue_current_precision(owner,namespace=namespace,spec=spec,request=req,bits=bits)
    def verify(wire,owner=b,req=r[0],spec=s,namespace=ns):
        return q.verify_current_precision_wire(owner,namespace=namespace,spec=spec,request=req,wire=wire)
    a=issue();w=q.receipt_wire(a);assert len(trace)==1
    owner,p,f=trace[0];query=Query.parse(p);o=query.orientations[0]
    assert owner is b and a.source.frame_sha==sha256(f.wire()).hexdigest() and a.source.pins==f.pins
    assert a.source.role==(query.scope,query.context,query.time,o.predicate,o.from_role,o.identity,o.to_role)
    assert a.source_calls==1 and a.source_bytes==len(p)+len(f.wire()) and not a.execution_permitted and b.dumps()==before
    clone=KnowledgeBody.loads(before);assert clone._owner is not b._owner
    trace.clear();assert verify(w,clone)[1]==a and len(trace)==1 and trace[0][0]is clone
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n')
    assert issue(req=alias)==a and verify(w,req=alias)[1]==a
    extra=replace(s,packets=(*s.packets,packet('target','unknown-src')))
    assert issue(spec=extra)==a
    # Valid independently encoded different numeric cell cannot match original source.
    alternate=q.encode_precision(np.array([[0,1,0],[1,0,0]],float),(8,4))
    assert alternate!=a.precision
    forged=q.receipt_wire(replace(a,precision=alternate));trace.clear()
    assert verify(forged)is None and len(trace)==1
    # Proof metadata, even if raw canonical receipt reconstructed, is not authority.
    foreign_req=replace(r[0],anchor=r[1].anchor)
    assert verify(w,req=foreign_req)is None
    reverse=packet("target","src:a",reverse=True);reverse_req=replace(r[0],packet=reverse);reverse_scope=replace(s,packets=(*s.packets,reverse))
    assert verify(w,req=reverse_req,spec=reverse_scope)is None
    trace.clear();assert verify(w,namespace='foreign')is None and not trace
    old_source=next(o for op,o in decode(before)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(old_source,revision=1)),expected_prior=0)
    fresh=issue();assert fresh.precision==a.precision and fresh.source!=a.source and fresh.binding_sha!=a.binding_sha
    assert verify(w)is None and verify(q.receipt_wire(fresh))[1]==fresh
    for field in ('source','binding_sha','scope_sha','query_sha'):
        # Wrong proof fields from prior revision; equal scope/query are not changed.
        v=getattr(a,field) if field in ('source','binding_sha') else '0'*64
        forged=replace(fresh,**{field:v})
        assert verify(q.receipt_wire(forged))is None
    assert verify(w,clone)[1]==a  # explicit historical snapshot, not current live owner/grant
    # A missing facet may be left absent but cannot be precision-filled.
    partial=issue(req=r[4],bits=(0,8));assert partial.logical_bits==24
    assert issue(req=r[4],bits=(1,8))is None
    assert issue(req=r[4],bits=(0,0)).logical_bits==0
    b.revoke(b.read(r[0].packet).pins[0]);assert verify(q.receipt_wire(fresh))is None


def test_bounded_receiver_rejects_malformed_numeric_and_scope_before_source_read(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;a=q.issue_current_precision(b,namespace=ns,spec=s,request=r[0],bits=(1,2));w=q.receipt_wire(a)
    n=int.from_bytes(w[4:8],'big');prefix=w[:8+n];precision=w[8+n:]
    def verify(wire,req=r[0],spec=s):return q.verify_current_precision_wire(b,namespace=ns,spec=spec,request=req,wire=wire)
    def forbidden(*a,**kw):raise AssertionError('malformed packet attempted HKB read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    invalid=[b'',bytearray(w),b'NEG1'+w[4:],w[:4]+(0).to_bytes(4,'big')+w[8:],w[:4]+((128<<10)+1).to_bytes(4,'big')+w[8:],w+b'\0',w[:-1],prefix+b'GQ1\x00\x00',prefix+b'GQ1\x41\x00',prefix+b'GQ1\x01\x90\x00',prefix+b'GQ1\x01\x11\x00',prefix+precision[:-1]+bytes([precision[-1]|1]),prefix+b'GQ1\x01\x20\xfc\x00']
    for wire in invalid:
        with pytest.raises(ValueError):verify(wire)
    for bits in ((1.0,2.),(-1,4),(1,9),(True,True),(1,)*65):
        with pytest.raises(ValueError):q.issue_current_precision(b,namespace=ns,spec=s,request=r[0],bits=bits)
    for pp in (packet('target','src:a',time=2),packet('target','src:a',reverse=True),packet('target','src:a',scope='other')):
        req=replace(r[0],packet=pp);sp=replace(s,packets=(*s.packets,pp))
        # A reversed single orientation is permitted scope but its independently
        # actual source receipt cannot match. Wrong context/time are rejected pre-I/O.
        if Query.parse(pp).time!=s.time or Query.parse(pp).scope!=s.scope:
            with pytest.raises(ValueError):verify(w,req,sp)
