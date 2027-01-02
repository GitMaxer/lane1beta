from dataclasses import replace
from .test_observed_ball_atlas import setup
from .observed_mixed_atlas import MixedGroup,observed_mixed_intersection
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall

def test_mixed_current_union_and_solver_caps():
    b,z,r=setup();ns=b._owner.namespace;before=b.dumps()
    pos=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),))
    def read(mode,**kw):return observed_mixed_intersection(b,namespace=ns,spec=z,positive=pos,candidates=r[4:],mode=mode,**kw)
    a=read('independent');s=read('separate');p=read('pair');d=read('dual')
    assert a.rows[0].state==s.rows[0].state==0 and p.rows[0].state==d.rows[0].state==-1
    assert a.source_calls==s.source_calls==p.source_calls==d.source_calls==4
    assert a.recipe_sha==s.recipe_sha==p.recipe_sha==d.recipe_sha
    assert a.anchors==s.anchors==p.anchors==d.anchors and b.dumps()==before
    assert p.rows[0].decisions[0].method=='mixed_pair' and d.rows[0].decisions[0].method=='mixed_dual'
    assert read('dual',max_dual_calls=2).rows[0].state==0
    assert read('pair',max_pair_checks=0,max_dual_calls=0).rows[0].state==0
    assert read('pair',max_pair_checks=2,max_dual_calls=0).rows[0].state==-1
    assert read('pair',max_reads=3).source_calls==0
    alias=replace(r[0],packet=b' '+r[0].packet+b' ')
    alt=replace(pos,balls=(replace(pos.balls[0],center=alias),))
    assert observed_mixed_intersection(b,namespace=ns,spec=z,positive=alt,candidates=r[4:],mode='dual')==d

def test_radius_ref_and_revocation():
    b,z,r=setup();ns=b._owner.namespace
    pos=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],radius_from=r[3],slack=.01),))
    a=observed_mixed_intersection(b,namespace=ns,spec=z,positive=pos,candidates=r[4:],mode='dual')
    assert a.scope_complete and a.source_calls==5
    b.revoke(b.read(r[3].packet).pins[0])
    c=observed_mixed_intersection(b,namespace=ns,spec=z,positive=pos,candidates=r[4:],mode='dual')
    assert c.status=='unqualified_mixed_anchor' and not c.rows and c.source_calls==3
