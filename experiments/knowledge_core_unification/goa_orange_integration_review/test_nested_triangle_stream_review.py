"""Independent G78/G82 nested suffix and minimal canonical sparse headers."""
from dataclasses import replace
from itertools import product
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,Frame
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet
from experiments.knowledge_core_unification.goa_orange_integration import progressive_triangle_wire as dense,sparse_triangle_stream as sparse,triangular_facet_wire as single
from experiments.knowledge_core_unification.goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_ball_atlas import setup

def pack_ref(values,widths):
    bits=''.join(format(v,'0'+str(w)+'b')if w else ''for v,w in zip(values,widths,strict=True))
    bits+='0'*((-len(bits))%8)
    return bytes(int(bits[i:i+8],2)for i in range(0,len(bits),8))

def headers_ref(delta):
    d=len(delta)
    if len(set(delta))==1:return (bytes([delta[0]]),)
    choices=[]
    if max(delta)<=1:choices.append(bytes([254])+pack_ref(delta,(1,)*d))
    entries=tuple((i,k)for i,k in enumerate(delta)if k)
    choices.append(bytes((253,len(entries)))+pack_ref(tuple(v for pair in entries for v in pair),(6,5)*len(entries)))
    choices.append(bytes([255])+pack_ref(delta,(5,)*d))
    return tuple(sorted(choices,key=len))

def test_exhaustive_increment_canonical_minimal_and_alternate_headers():
    count=0;alts=0
    for d in (1,2,3,4,5):
        for delta in product(range(4),repeat=d):
            e=TriangleEnvelope(delta,tuple((1<<(2*k))-1 for k in delta))
            sw=sparse.encode_sparse_triangle_stream((e,));dw=dense.encode_triangle_prefix_stream((e,))
            opts=headers_ref(delta);suffix=pack_ref(e.codes,tuple(2*k for k in delta))
            assert sw==b'GTQ2'+bytes((d,1))+opts[0]+suffix and sparse.decode_sparse_triangle_stream(sw)==(e,)
            assert dense.decode_triangle_prefix_stream(dw)==(e,) and len(sw)<=len(dw)
            for alt in opts[1:]:
                with pytest.raises(ValueError):sparse.decode_sparse_triangle_stream(b'GTQ2'+bytes((d,1))+alt+suffix)
                alts+=1
            count+=1
    assert count==1364 and alts>1000
    # Malformed sparse index order, duplicated index, zero/out-of-range delta,
    # noncanonical width/flags, padding, count and trailing bytes.
    cases=[]
    for entries in ((2,1,1,1),(1,1,1,2),(0,0),(0,17),(63,1)):
        cases.append(b'GTQ2'+bytes((8,1,253,len(entries)//2))+pack_ref(entries,(6,5)*(len(entries)//2))+b'\0')
    cases.extend((b'GTQ2\x08\x01\xfd\x00',b'GTQ2\x08\x01\xfd\x09',b'GTQ2\x08\x01\xfc',b'GTQ2\x08\x01\xff\0',b'GTQ2\x08\x11\0',b'GTQ2\x00\x01\0'))
    for wire in cases:
        with pytest.raises(ValueError):sparse.decode_sparse_triangle_stream(wire)
    # First zero-depth is valid; second zero delta (duplicate stage) is not.
    for prefix,decoder in ((b'GTQ1',dense.decode_triangle_prefix_stream),(b'GTQ2',sparse.decode_sparse_triangle_stream)):
        assert decoder(prefix+b'\x08\x01\0')[0].logical_bits==0
        with pytest.raises(ValueError):decoder(prefix+b'\x08\x02\0\0')
        with pytest.raises(ValueError):decoder(prefix+b'\x01\x02\x10'+b'\xff'*4+b'\x01\0')

def test_independent_child_path_suffix_and_16_prefix_maximum():
    rng=np.random.default_rng(42101);n=0
    for d in (1,9,24,64):
        for _ in range(12):
            p=rng.dirichlet([.25,.6,1.3],d);p[:min(d,3)]=np.eye(3)[:min(d,3)]
            k=np.zeros(d,dtype=int);levels=[tuple(k)]
            for j in range(15):
                q=np.minimum(16,k+rng.integers(0,3,d))
                if np.array_equal(q,k):
                    free=np.flatnonzero(k<16)
                    if len(free)==0:break
                    q[free[0]]+=1
                k=q;levels.append(tuple(k))
            cells=tuple(triangular_envelope(p,lv)for lv in levels);dw=dense.encode_triangle_prefix_stream(cells);sw=sparse.encode_sparse_triangle_stream(cells)
            for decode_fn,wire in ((dense.decode_triangle_prefix_stream,dw),(sparse.decode_sparse_triangle_stream,sw)):
                decoded=decode_fn(wire,engine='vectorized');assert decoded==cells
                assert all(x.vertices.tobytes()==y.vertices.tobytes()for x,y in zip(cells,decoded))
                for bad in (wire+b'\0',wire[:-1],bytearray(wire),b'NEG!'+wire[4:]):
                    with pytest.raises(ValueError):decode_fn(bad)
            assert len(sw)<=len(dw)
            for prior,nxt in zip(cells,cells[1:]):
                assert all(new>>(2*(db-da))==old for old,new,da,db in zip(prior.codes,nxt.codes,prior.depths,nxt.depths))
            n+=len(cells)
    assert n>650
    for fun in (dense.encode_triangle_prefix_stream,sparse.encode_sparse_triangle_stream):
        with pytest.raises(ValueError):fun((TriangleEnvelope((1,),(0,)),TriangleEnvelope((2,),(15,))))
        with pytest.raises(ValueError):fun((TriangleEnvelope((0,),(0,)),)*17)

def test_actual_progressive_source_one_frame_exact_current_constituents(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;before=b.dumps()
    levels=tuple((i//2,(i+1)//2)for i in range(1,17))
    stock=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def read(owner,p,*a,**kw):
        f=stock(owner,p,*a,**kw);reads.append((owner,p,f));return f
    def wire(self,*a,**kw):frames.append(self);return fw(self,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',read);monkeypatch.setattr(Frame,'wire',wire)
    kw=dict(namespace=ns,spec=s,request=r[0]);sep=tuple(single.issue_current_triangle(b,**kw,depths=k)for k in levels)
    reads.clear();frames.clear();a=dense.issue_progressive_triangle(b,**kw,levels=levels)
    assert a.receipts==sep and len(reads)==len(frames)==1
    owner,p,f=reads[0];q=Query.parse(p);o=q.orientations[0];proof=sep[0].source
    assert owner is b and (proof.frame_sha,proof.pins,proof.role)==(sha256(fw(f)).hexdigest(),f.pins,(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role))
    assert a.source_calls==1 and a.source_bytes==len(p)+len(fw(f)) and not a.execution_permitted
    assert a.repeated_whole_wire_bytes==sum(len(single.triangle_receipt_wire(x))for x in sep)
    assert a.repeated_coordinate_wire_bytes==sum(x.coordinate_wire_bytes for x in sep)
    clone=KnowledgeBody.loads(before);reads.clear();frames.clear()
    e,v=dense.verify_progressive_triangle_wire(clone,**kw,wire=a.wire)
    assert v==a and len(reads)==len(frames)==1 and reads[0][0]is clone
    # Fabricate a valid complete nested stream from distinct numerical source
    # and keep original current metadata: full canonical reissue must refuse.
    n=int.from_bytes(a.wire[4:8],'big');pfx=a.wire[:8+n]
    other=tuple(triangular_envelope(np.array([[0,1,0],[1,0,0.]]),k)for k in levels)
    assert dense.encode_triangle_prefix_stream(other)!=a.path_stream
    assert dense.verify_progressive_triangle_wire(b,**kw,wire=pfx+dense.encode_triangle_prefix_stream(other))is None
    tamper=bytearray(a.wire);tamper[14]^=1
    assert dense.verify_progressive_triangle_wire(b,**kw,wire=bytes(tamper))is None
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n')
    assert dense.issue_progressive_triangle(b,**dict(kw,request=alias),levels=levels)==a
    obs=next(o for op,o in decode(before)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=dense.issue_progressive_triangle(b,**kw,levels=levels)
    assert fresh.path_stream==a.path_stream and fresh.wire!=a.wire
    assert dense.verify_progressive_triangle_wire(b,**kw,wire=a.wire)is None
    assert dense.verify_progressive_triangle_wire(clone,**kw,wire=a.wire)[1]==a
    b.revoke(b.read(r[0].packet).pins[0]);assert dense.verify_progressive_triangle_wire(b,**kw,wire=fresh.wire)is None
    assert dense.issue_progressive_triangle(b,**dict(kw,request=r[4]),levels=((0,1),(0,16)))is not None
    assert dense.issue_progressive_triangle(b,**dict(kw,request=r[4]),levels=((0,1),(1,16)))is None
    def forbidden(*a,**kw):raise AssertionError('malformed nested stream attempted actual source read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    for bad in (a.wire+b'\0',a.wire[:-1],pfx+b'GTQ1\x02\x02\0\0',pfx+b'GTQ1\x02\x01\xff\0\0',pfx+b'GTQ1\x02\x11\0'):
        with pytest.raises(ValueError):dense.verify_progressive_triangle_wire(b,**kw,wire=bad)
    for pp in (packet('target','src:a',time=2),packet('target','src:a',scope='other')):
        with pytest.raises(ValueError):dense.verify_progressive_triangle_wire(b,**dict(kw,spec=replace(s,packets=(*s.packets,pp)),request=replace(r[0],packet=pp)),wire=a.wire)
