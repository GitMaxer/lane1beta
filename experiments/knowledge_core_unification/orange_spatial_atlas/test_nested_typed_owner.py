from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import pytest
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_geometry import TypedWitness
from experiments.knowledge_core_unification.orange_spatial_atlas.nested_typed_owner import NestedTypedOwner

def W(epoch,obs,archive='a'*64):
    return TypedWitness('OEWN','node',epoch,archive,tuple((r,tuple(t))for r,t in sorted(obs.items())))
def test_owner_extension_local_receipt_revalidation_and_revoked_no_resurrection():
    o=NestedTypedOwner();a=W(0,{1:[2,3],4:[5]});l=o.register(a,9)
    p=o.issue_role(l,1);u=o.issue_role(l,4);base=o.read(l)
    b=W(1,{1:[2,3],4:[5],8:[9]});m=o.extend(l,b)
    with pytest.raises(ValueError):o.read(l)
    assert o.read(m).prefix(64)==base.payload
    p2=o.refresh_role(m,p,width=256);assert p2.width==256
    assert o.refresh_role(m,u).local_pin==u.local_pin
    c=W(2,{1:[2,3],8:[9]});n=o.revise(m,c,4)
    assert o.refresh_role(n,p2).local_pin==p2.local_pin
    with pytest.raises(ValueError):o.refresh_role(n,u)
    d=W(3,{1:[2,3],4:[5],8:[9]});r=o.revise(n,d,4)
    with pytest.raises(ValueError):o.refresh_role(r,u)
    assert o.issue_role(r,4).version==2
    with pytest.raises(ValueError):o.refresh_role(r,replace(p2,version=9))
    with pytest.raises(ValueError):o.verify_packet(r,base.wire())
    assert o.verify_packet(r,o.read(r).wire())==o.read(r)
    o.retire(r)
    with pytest.raises(ValueError):o.read(r)
    with pytest.raises(ValueError):o.register(a,9)

def test_concurrent_compare_and_swap_and_archive_change():
    o=NestedTypedOwner();l=o.register(W(0,{1:[2],4:[5]}),9);p=o.issue_role(l,4)
    def act(n):
        try:return o.revise(l,W(1,{1:[n],4:[5]}),1)
        except ValueError:return None
    with ThreadPoolExecutor(2)as pool:ans=list(pool.map(act,[3,7]))
    assert sum(x is not None for x in ans)==1
    r=next(x for x in ans if x is not None)
    assert o.refresh_role(r,p).local_pin==p.local_pin
    s=o.revise(r,W(2,{1:[8],4:[5]},'b'*64),1)
    with pytest.raises(ValueError):o.refresh_role(s,p)
