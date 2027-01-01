from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from .geometry import Axis,Geometry,make_geometry
from .weighted_spectrum import WeightedGeometry
from .source_atlas import SourceAtlas,Observation

def obs(s,v):
    return Observation(s,sha256(s.encode()).hexdigest(),tuple(map(float,v)))

def owner():
    b=make_geometry(12,"bridge");g=WeightedGeometry(b,np.full(32,1/32))
    e=Geometry((Axis("additional",-1.,1.),),np.arange(1,225,dtype=float)[:,None]/20)
    return SourceAtlas(g,e)

def test_prefix_identity_revocation_and_atomicity():
    a=owner();x=obs("base",[0,0,0,.5,0]);y=obs("extra1",[.2]);z=obs("extra2",[.3])
    l=a.register("identity-a",x,extra=y);k=a.register("identity-b",x,extra=z)
    assert np.array_equal(a.read(l),a.read(k))
    p=a.lease("identity-a",256);q=a.lease("identity-a",512)
    assert np.array_equal(a.read(p),a.read(q)[:256])
    assert not np.array_equal(a.read(q),a.read(a.lease("identity-b",512)))
    with pytest.raises(ValueError):a.read(replace(p,execution_permitted=True))
    with pytest.raises(ValueError):a.read(replace(p,revision=True))
    old=a.read(q)
    with pytest.raises(ValueError):a.revise_base(l,obs("bad",[3,0,0,.5,0]))
    assert np.array_equal(a.read(q),old)
    l2,r=a.revise_base(l,obs("base-new",[.1,0,0,.5,0]))
    assert r.extra_retired and r.protected_base_coordinates>0
    with pytest.raises(ValueError):a.read(q)
    with pytest.raises(ValueError):a.lease("identity-a",512)
    assert np.array_equal(a.read(k),old[:64])
    with pytest.raises(ValueError):a.revise_extra(l2,y)
    l3=a.revise_base(l2,x)[0]
    with pytest.raises(ValueError):a.read(l)
    assert np.array_equal(a.read(l3),old[:64])
    a.retire(l3)
    with pytest.raises(ValueError):a.register("identity-a",x)
    with pytest.raises(ValueError):a.read(l3)

def test_source_extra_revision_and_foreign_session():
    a,b=owner(),owner();x=obs("base",[0,0,0,.5,0]);y=obs("extra",[.2])
    l=a.register("id",x);bl=b.register("id",x)
    with pytest.raises(ValueError):a.read(bl)
    with pytest.raises(ValueError):a.lease("id",256)
    n=a.revise_extra(l,y)
    assert np.array_equal(a.read(n),b.read(bl))
    with pytest.raises(ValueError):a.read(l)
    with pytest.raises(ValueError):a.revise_extra(n,x)
    assert np.array_equal(a.read(a.lease("id",512))[:64],a.read(n))
