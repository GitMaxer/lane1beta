from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from .nested_role_binding import NestedBinding
from .source_relation_atlas import SourceRelationAtlas,PhaseSource,Fact

def pin(x):return sha256(str(x).encode()).hexdigest()
def fact(i,roles,w=None):return Fact(str(i),"source:"+str(i),pin(i if w is None else w),roles)

def build():
    z=np.exp(1j*np.random.default_rng(42).normal(size=(30,32)))
    return SourceRelationAtlas(PhaseSource(z,pin("generation")),NestedBinding.seeded(5,1),8),z

def test_local_source_tree_and_query_proofs():
    a,z=build();b,_=build();l=a.lease
    l,r=a.revise(l,2,fact(1,(1,2,3)));assert r.updated_nodes==4 and a.verify_rebuild(l)
    q,p=a.request(l,{0:1,1:2},2);assert a.check_candidate(p,3)
    with pytest.raises(ValueError):a.check_candidate(p,4)
    assert not a.check_candidate(a.request(l,{0:1,1:2},2)[1],4)
    with pytest.raises(ValueError):a.request(l,{0:1,1:4},2)
    with pytest.raises(ValueError):a.geometry(b.lease)
    n,_=a.revise(l,5,fact(2,(1,2,4)));assert a.verify_rebuild(n)
    with pytest.raises(ValueError):a.request(n,{0:1,1:2},2)
    with pytest.raises(ValueError):a.check_candidate(p,3)
    n,_=a.revise(n,5,None);assert a.verify_rebuild(n)
    q2,p2=a.request(n,{0:1,1:2},2);assert np.array_equal(q,q2)
    with pytest.raises(ValueError):a.revise(n,5,fact(2,(1,2,4),w="new"))
    with pytest.raises(ValueError):a.check_candidate(replace(p2,execution_permitted=True),3)
    n,_=a.revise(n,2,fact(1,(1,2,5),w="correction"))
    assert a.verify_rebuild(n)and a.check_candidate(a.request(n,{0:1,1:2},2)[1],5)
    with pytest.raises(ValueError):a.revise(n,2,fact(1,(1,2,3)))
    assert a.verify_rebuild(n)

def test_blocked_exact_binary_tree_parity():
    z=np.exp(1j*np.random.default_rng(42).normal(size=(30,32)))
    src=PhaseSource(z,pin("generation"));binder=NestedBinding.seeded(5,1)
    owners=[SourceRelationAtlas(src,binder,16,block_size=b)for b in (1,2,4,8,16)]
    leases=[a.lease for a in owners]
    rng=np.random.default_rng(43);active={}
    for step in range(100):
        slot=int(rng.integers(16));old=active.get(slot)
        if old is not None and step%4==0:f=None;del active[slot]
        else:
            ident=str(old.identity if old else step+100);f=Fact(ident,"observed",pin((step,slot)),tuple(map(int,rng.integers(30,size=3))));active[slot]=f
        for i,a in enumerate(owners):
            leases[i],receipt=a.revise(leases[i],slot,f);assert a.verify_rebuild(leases[i])
            assert receipt.computed_contributions==(1,2,4,8,16)[i]
        assert all(np.array_equal(owners[0].geometry(leases[0]),a.geometry(l))for a,l in zip(owners,leases))
        assert len({l.root for l in leases})==1
    assert owners[2].geometry_bytes*4==owners[0].geometry_bytes

def test_batched_block_exact():
    z=np.exp(1j*np.random.default_rng(42).normal(size=(30,128)))
    src=PhaseSource(z,pin("generation"));binder=NestedBinding.seeded(5,4)
    a=SourceRelationAtlas(src,binder,16,block_size=4);b=SourceRelationAtlas(src,binder,16,block_size=4,batched=True)
    l=a.lease;n=b.lease
    for i in range(16):
        f=fact(i,(i,i+1,i+2));l,_=a.revise(l,i,f);n,_=b.revise(n,i,f)
        assert np.array_equal(a.geometry(l),b.geometry(n))and l.root==n.root
    assert b.verify_rebuild(n)
