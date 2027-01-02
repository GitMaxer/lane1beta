"""Independent G74/G76 scalar/vector and exact current wire review."""
from dataclasses import replace
from hashlib import sha256
from itertools import product
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode,LABELS
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec,_SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration import triangular_facet_geometry as t, triangular_facet_wire as w
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_ball_atlas import setup

def parity(a,b):
    assert a==b
    for name in ('vertices','offset','scales'):
        x,y=getattr(a,name),getattr(b,name)
        assert x.tobytes()==y.tobytes() and not x.flags.writeable and not y.flags.writeable
    wa=w.encode_triangle_wire(a);wb=w.encode_triangle_wire(b)
    assert wa==wb
    for engine in ('scalar','vectorized'):
        got=w.decode_triangle_wire(wa,engine=engine)
        assert got==a and got.vertices.tobytes()==a.vertices.tobytes()

def test_exhaustive_code_paths_mixed_depth_and_boundary_ties():
    paths=tuple((d,c)for d in range(6)for c in range(4**d))
    for j in range(0,len(paths),64):
        block=paths[j:j+64];deps,codes=map(tuple,zip(*block))
        parity(t.TriangleEnvelope(deps,codes),t.TriangleEnvelope(deps,codes,engine='vectorized'))
    # Every dyadic point in 1/32 grid, plus either side of near-half boundaries.
    p=np.asarray([(i/32,j/32,(32-i-j)/32)for i in range(33)for j in range(33-i)])
    near=[]
    for j in range(3):
        q=np.full(3,.25);q[j]=.5
        for direction in (0.,1.):
            a=q.copy();a[j]=np.nextafter(.5,direction);a[(j+1)%3]=1-a[j]-a[(j+2)%3];near.append(a)
    p=np.vstack((p,near,[[.5,.5-5e-11,0],[1,5e-11,0],[np.nan]*3]))
    rng=np.random.default_rng(36501)
    for count in (1,9,24,64):
        for j in range(0,len(p),count):
            x=p[j:j+count];depths=rng.integers(0,17,len(x));depths[np.isnan(x).all(-1)]=0
            parity(t.triangular_envelope(x,depths),t.triangular_envelope(x,depths,engine='vectorized'))
    for j in range(30):
        x=rng.dirichlet([.15,.85,1.3],64);x[:3]*=1-5e-11
        depths=rng.integers(0,17,64)
        parity(t.triangular_envelope(x,depths),t.triangular_envelope(x,depths,engine='vectorized'))
    # Max wire width mixed depth, full uint32 paths and encoding boundary.
    depth=(15,)+(16,)*63;code=tuple((1<<(2*d))-1 for d in depth)
    e=t.TriangleEnvelope(depth,code,engine='vectorized')
    assert len(w.encode_triangle_wire(e))==301 and e.logical_bits==2046
    parity(e,t.TriangleEnvelope(depth,code))
    assert len(w.encode_triangle_wire(t.TriangleEnvelope((16,)*64,((1<<32)-1,)*64)))==261

def test_adversarial_triangle_wire_preflight_and_current_source(monkeypatch):
    b,s,r=setup();ns=b._owner.namespace;before=b.dumps();stock=KnowledgeBody.read;reads=[]
    def count(owner,p,*a,**kw):
        f=stock(owner,p,*a,**kw);reads.append((owner,p,f));return f
    monkeypatch.setattr(KnowledgeBody,'read',count)
    def issue(owner=b,req=r[0],spec=s,depths=(5,16),namespace=ns,engine='scalar'):
        return w.issue_current_triangle(owner,namespace=namespace,spec=spec,request=req,depths=depths,engine=engine)
    def verify(wire,owner=b,req=r[0],spec=s,namespace=ns,engine='vectorized'):
        return w.verify_current_triangle_wire(owner,namespace=namespace,spec=spec,request=req,wire=wire,engine=engine)
    a=issue();av=issue(engine='vectorized');assert a==av and len(reads)==2
    owner,p,f=reads[0];q=Query.parse(p);o=q.orientations[0]
    assert owner is b and a.source.frame_sha==sha256(f.wire()).hexdigest() and a.source.pins==f.pins
    assert a.source.role==(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role)
    assert a.source_calls==1 and a.source_bytes==len(p)+len(f.wire()) and not a.execution_permitted
    wire=w.triangle_receipt_wire(a);assert wire==w.triangle_receipt_wire(av,engine='vectorized')
    clone=KnowledgeBody.loads(before);reads.clear();e,got=verify(wire,clone)
    assert got==a and len(reads)==1 and reads[0][0]is clone and b.dumps()==before
    other=t.TriangleEnvelope(e.depths,((e.codes[0]+1)%(4**e.depths[0]),e.codes[1]))
    forged=w.triangle_receipt_wire(replace(a,packet=w.encode_triangle_wire(other)))
    reads.clear();assert verify(forged)is None and len(reads)==1
    bad=bytearray(wire);bad[14]^=1;assert verify(bytes(bad))is None
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n')
    assert issue(req=alias,engine='vectorized')==a and verify(wire,req=alias)[1]==a
    reads.clear();assert verify(wire,namespace='foreign')is None and not reads
    assert verify(wire,req=replace(r[0],identity=r[1].identity))is None
    reverse=packet('target','src:a',reverse=True)
    assert verify(wire,req=replace(r[0],packet=reverse),spec=replace(s,packets=(*s.packets,reverse)))is None
    obs=next(o for op,o in decode(before)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0);new=issue(engine='vectorized')
    assert new.packet==a.packet and new.source!=a.source and new.binding_sha!=a.binding_sha
    assert verify(wire)is None and verify(w.triangle_receipt_wire(new))[1]==new and verify(wire,clone)[1]==a
    b.revoke(b.read(r[0].packet).pins[0]);assert verify(w.triangle_receipt_wire(new))is None
    assert issue(req=r[4],depths=(0,16),engine='vectorized')is not None
    assert issue(req=r[4],depths=(1,16),engine='vectorized')is None
    # Invalid framing, noncanonical width/flags, padding, over-cap input: no HKB I/O.
    n=int.from_bytes(wire[4:8],'big');prefix=wire[:8+n]
    uniform=t.TriangleEnvelope((1,1),(1,3));u=w.encode_triangle_wire(uniform)
    mixed=w.encode_triangle_wire(t.TriangleEnvelope((1,16),(2,(1<<32)-1)))
    bad_numeric=(b'GT1\x00\x00',b'GT1\x41\x00',b'GT1\x01\x11',b'GT1\x01\xff\x08',b'GT1\x02\xff\x08\x40'+u[5:],u[:-1]+bytes([u[-1]|1]),mixed[:6]+bytes([mixed[6]|1])+mixed[7:],mixed+b'\0',mixed[:-1],b'GT1'+b'\0'*299)
    def forbidden(*a,**kw):raise AssertionError('malformed triangle source packet read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    for bad in bad_numeric:
        with pytest.raises(ValueError):verify(prefix+bad)
    for bad in (wire+b'\0',wire[:-1],wire[:4]+((128<<10)+1).to_bytes(4,'big')+wire[8:],bytearray(wire)):
        with pytest.raises(ValueError):verify(bad)
    for depths in ((1.0,2.),(-1,4),(1,17),(True,True),(1,)*65):
        with pytest.raises(ValueError):issue(depths=depths,engine='vectorized')
    with pytest.raises(ValueError):issue(engine='bad')
    for pp in (packet('target','src:a',time=2),packet('target','src:a',scope='other')):
        with pytest.raises(ValueError):verify(wire,req=replace(r[0],packet=pp),spec=replace(s,packets=(*s.packets,pp)))

def test_actual_64_facet_mixed_depth_source_roundtrip_all_engines():
    rng=np.random.default_rng(36503)
    b=KnowledgeBody('n36-64',('x','src:x'),{'loc':('observer','object')})
    point=rng.dirichlet([.3,.7,1.4],64)@_SIMPLEX
    for g in range(2):b.write(witness('target','src:x','x',point.ravel(),f'x:{g}',labels=LABELS[:64],source=f'x:{g}'))
    p=packet('target','src:x');f=b.read(p);r=FacetRequest(f.anchor,f.identity,p)
    s=RegionSpec('target','scope','target',1,LABELS[:64],(p,));before=b.dumps();cold=KnowledgeBody.loads(before)
    kw=dict(namespace=b._owner.namespace,spec=s,request=r)
    for _ in range(12):
        depth=rng.integers(0,17,64);a=w.issue_current_triangle(b,**kw,depths=depth);v=w.issue_current_triangle(b,**kw,depths=depth,engine='vectorized')
        assert a==v and a.source.pins==f.pins and a.source.frame_sha==sha256(f.wire()).hexdigest()
        wire=w.triangle_receipt_wire(a)
        sa,sha=w.verify_current_triangle_wire(cold,**kw,wire=wire)
        ve,shv=w.verify_current_triangle_wire(cold,**kw,wire=wire,engine='vectorized')
        assert sha==shv==a;parity(sa,ve)
    assert b.dumps()==cold.dumps()==before
