import pytest
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_geometry import TypedWitness,verify
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_owner import NestedTypedOwner
from experiments.knowledge_core_unification.orange_spatial_atlas.prepared_typed_owner import PreparedTypedOwner

def W(n,obs):
    return TypedWitness('OEWN','node',n,'a'*64,tuple((r,tuple(t))for r,t in sorted(obs.items())))
def test_prepared_exact_comparator_and_no_stale_access():
    a=W(0,{1:[2,3],4:[5]});b=W(1,{1:[2,3],4:[5],8:[9]});c=W(2,{1:[2,3],8:[9]});d=W(3,{1:[2,3],4:[5],8:[9]})
    owners=[NestedTypedOwner(),PreparedTypedOwner()];L=[o.register(a,9)for o in owners]
    for f,w in [('extend',b),('extend',None),('revise',c),('revise',d)]:
        old=L[:];L=[getattr(o,f)(l,w)if f=='extend'else o.revise(l,w,4)for o,l in zip(owners,L)]
        v=[o.read(l)for o,l in zip(owners,L)];assert v[0].wire()==v[1].wire()
        if w is not None:assert verify(v[1],w)
        for i,o in enumerate(owners):
            assert o.verify_packet(L[i],v[i].wire())==v[i]
            with pytest.raises(ValueError):o.read(old[i])
            with pytest.raises(ValueError):o.verify_packet(L[i],v[i].wire()+b'\0')
    for o,l in zip(owners,L):o.retire(l)
    with pytest.raises(ValueError):owners[1].read(L[1])
