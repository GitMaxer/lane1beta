from dataclasses import replace
from .test_observed_ball_atlas import setup
from .observed_mixed_atlas import MixedGroup,observed_mixed_intersection
from .observed_compact_mixed_atlas import observed_compact_mixed_intersection
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode

def test_actual_current_cells_same_source_and_bounds():
    b,z,r=setup();ns=b._owner.namespace;before=b.dumps()
    pos=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),))
    kw=dict(namespace=ns,spec=z,positive=pos,candidates=r[4:])
    full=observed_mixed_intersection(b,**kw,mode='dual')
    tri=observed_compact_mixed_intersection(b,**kw,precision=(3,3),mode='joint')
    box=observed_compact_mixed_intersection(b,**kw,precision=(2,2),codec='box')
    assert full.recipe_sha==tri.original_recipe_sha==box.original_recipe_sha
    assert full.source_calls==tri.source_calls==box.source_calls==4 and tri.logical_bits==box.logical_bits
    assert full.anchors==tri.anchors==box.anchors and b.dumps()==before
    assert all(t.source==x.source==f.source for t,x,f in zip(tri.rows,box.rows,full.rows))
    assert tri.rows[0].actual_precision==(0,3) and tri.rows[0].state==-1 and tri.rows[0].binding_sha
    assert not tri.execution_permitted and not tri.rows[0].execution_permitted
    strict=observed_compact_mixed_intersection(b,**kw,precision=(3,3),missing='refuse')
    assert not strict.scope_complete and strict.rows[0].state is None and strict.rows[0].cell_packet is None
    clone=KnowledgeBody.loads(before)
    assert observed_compact_mixed_intersection(clone,**kw,precision=(3,3),mode='joint')==tri
    alias=replace(r[0],packet=b' '+r[0].packet+b' ')
    alt=replace(pos,balls=(replace(pos.balls[0],center=alias),))
    assert observed_compact_mixed_intersection(b,**dict(kw,positive=alt),precision=(3,3),mode='joint')==tri
    obs=next(o for op,o in decode(before)['actions']if op=='write'and o['left']=='src:partial')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=observed_compact_mixed_intersection(b,**kw,precision=(3,3),mode='joint')
    assert fresh.rows[0].cell_packet==tri.rows[0].cell_packet and fresh.rows[0].binding_sha!=tri.rows[0].binding_sha

def test_aggregate_read_solver_cap_and_exclusion():
    b,z,r=setup();ns=b._owner.namespace
    impossible=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),))
    broad=MixedGroup((AnchorComparison(r[0],r[1],100.),),(AnchorBall(r[0],5.),))
    kw=dict(namespace=ns,spec=z,positive=broad,exclusions=(impossible,),candidates=r[4:],precision=(3,3),mode='joint')
    cap=observed_compact_mixed_intersection(b,**kw,max_solver_calls=0)
    full=observed_compact_mixed_intersection(b,**kw)
    assert cap.solver_calls==0 and cap.rows[0].state==0 and full.rows[0].state==1
    assert observed_compact_mixed_intersection(b,**kw,max_reads=3).source_calls==0
    b.revoke(b.read(r[0].packet).pins[0])
    refused=observed_compact_mixed_intersection(b,**kw);assert refused.status=='unqualified_mixed_anchor' and not refused.rows

def test_decision_model_binding_distinct_from_current_candidate_cell():
    b,z,r=setup();ns=b._owner.namespace;raw=b.dumps()
    pos=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],radius_from=r[3],slack=.01),))
    kw=dict(namespace=ns,spec=z,positive=pos,candidates=r[4:],precision=(3,3),mode='joint')
    a=observed_compact_mixed_intersection(b,**kw)
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:q')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=observed_compact_mixed_intersection(b,**kw)
    assert a.radii2==fresh.radii2 and a.recipe_sha==fresh.recipe_sha and a.model_sha!=fresh.model_sha
    assert all(x.binding_sha==y.binding_sha and x.cell_packet==y.cell_packet and x.decision_sha!=y.decision_sha for x,y in zip(a.rows,fresh.rows))
    fixed=observed_compact_mixed_intersection(b,**dict(kw,mode='independent'))
    assert fixed.model_sha==fresh.model_sha and fixed.rows[0].binding_sha==fresh.rows[0].binding_sha and fixed.rows[0].decision_sha!=fresh.rows[0].decision_sha
