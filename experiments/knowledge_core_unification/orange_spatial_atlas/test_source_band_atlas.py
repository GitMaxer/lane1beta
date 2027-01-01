from hashlib import sha256
from dataclasses import replace
import numpy as np
import pytest
from .source_relation_atlas import Fact,PhaseSource
from .source_band_atlas import SourceBandAtlas
from .nested_role_binding import NestedBinding
from .adaptive_atlas_bands import MedianTree
from .role_binding import RoleBinding

def pin(x):return sha256(str(x).encode()).hexdigest()
def fact(i,roles,w=None):return Fact(str(i),"observed",pin(i if w is None else w),roles)
def build(p=0):
    z=np.exp(1j*np.random.default_rng(42).normal(size=(30,256)))
    src=PhaseSource(z,pin('source'));b=NestedBinding.seeded(5,8)
    keys=np.array([(i,i+1)for i in range(20)])
    zz=z[keys];x=RoleBinding.real(b.bands[0].role(zz[:,0,:32],0)*b.bands[0].role(zz[:,1,:32],1))
    tree=MedianTree.fit(x,4)
    a=SourceBandAtlas(src,b,tree,16,global_bands=p,initial=tuple(fact(i,(i,i+1,i+2))for i in range(8)))
    return a
def test_same_key_exact_and_stale_query():
    for p in (0,1):
        a=build(p);l=a.lease;before=a.geometry(l);q,permit=a.request(l,(0,1));assert a.check_candidate(permit,2)
        q,permit=a.request(l,(0,1));n,r=a.revise(l,0,fact(0,(0,1,25),'changed'))
        assert r.layout_changed is False and a.verify_rebuild(n) and r.preserved_coordinates>0
        assert np.count_nonzero(before==a.geometry(n))*2>=r.preserved_coordinates
        with pytest.raises(ValueError):a.geometry(l)
        with pytest.raises(ValueError):a.check_candidate(permit,2)
        q,new=a.request(n,(0,1));assert a.check_candidate(new,25)
        with pytest.raises(ValueError):a.check_candidate(new,25)
        with pytest.raises(ValueError):a.revise(n,0,fact(0,(0,1,2)))
        assert a.verify_rebuild(n)
def test_key_change_full_refresh_and_conflict():
    a=build();l=a.lease
    n,r=a.revise(l,8,fact(8,(0,1,26)));assert len(r.rebuilt_cells)==5 and a.verify_rebuild(n)
    with pytest.raises(ValueError):a.request(n,(0,1))
    n,_=a.revise(n,8,None);assert a.verify_rebuild(n)
    q,p=a.request(n,(0,1));assert not a.check_candidate(p,26)
    with pytest.raises(ValueError):a.revise(n,8,fact(8,(0,1,26),'new'))
    with pytest.raises(ValueError):a.request(n,(29,29))
    with pytest.raises(ValueError):a.geometry(build().lease)

def test_floor_policy_distinct_chart_and_no_unfunded():
    a=build();src=a._source;b=a._binder;t=a._tree
    f=tuple(x for x in a._slots if x is not None)
    floor=SourceBandAtlas(src,b,t,16,initial=f,policy='floor')
    assert floor.lease.geometry!=a.lease.geometry
    alloc,counts,_=floor.layout(floor.lease);assert all(k>0 for k,n in zip(alloc,counts)if n>0)
    with pytest.raises(ValueError):SourceBandAtlas(src,b,t,16,initial=f,policy='bad')
