from dataclasses import replace
from .test_observed_ball_atlas import setup
from .observed_mixed_atlas import MixedGroup,observed_mixed_intersection
from .observed_progressive_mixed_atlas import observed_progressive_mixed_intersection
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall
from .progressive_triangle_wire import decode_triangle_prefix_stream
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode

def test_actual_progressive_source_once_partial_and_cold_clone():
    b,z,r=setup();ns=b._owner.namespace;before=b.dumps()
    pos=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),))
    kw=dict(namespace=ns,spec=z,positive=pos,candidates=r[4:],budgets=(4,12,24))
    a=observed_progressive_mixed_intersection(b,**kw,policy='active')
    full=observed_mixed_intersection(b,namespace=ns,spec=z,positive=pos,candidates=r[4:],mode='dual')
    assert a.source_calls==full.source_calls==4 and a.source_bytes==full.source_bytes and a.anchors==full.anchors
    assert a.original_recipe_sha==full.recipe_sha and b.dumps()==before and not a.execution_permitted
    e=decode_triangle_prefix_stream(a.rows[0].path_stream)
    assert all(x.depths[0]==0 for x in e) and a.rows[0].stages[-1].logical_bits<=24
    assert all(x.stages[-1].callbacks<=16 and not x.execution_permitted for x in a.rows)
    clone=KnowledgeBody.loads(before)
    assert observed_progressive_mixed_intersection(clone,**kw,policy='active')==a
    alias=replace(r[0],packet=b' '+r[0].packet+b' ')
    alt=replace(pos,balls=(replace(pos.balls[0],center=alias),))
    assert observed_progressive_mixed_intersection(b,**dict(kw,positive=alt),policy='active')==a
    strict=observed_progressive_mixed_intersection(b,**kw,missing='refuse')
    assert strict.rows[0].state is None and not strict.scope_complete
    cap=observed_progressive_mixed_intersection(b,**kw,max_callbacks=1)
    assert all(x.stages[-1].callbacks==1 for x in cap.rows)
    assert observed_progressive_mixed_intersection(b,**kw,max_reads=3).source_calls==0

def test_actual_model_revision_invalidates_decision_stream_binding():
    b,z,r=setup();ns=b._owner.namespace;raw=b.dumps()
    pos=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],radius_from=r[3],slack=.01),))
    kw=dict(namespace=ns,spec=z,positive=pos,candidates=r[4:],budgets=(4,12,24),policy='active')
    a=observed_progressive_mixed_intersection(b,**kw)
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:q')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=observed_progressive_mixed_intersection(b,**kw)
    assert a.recipe_sha==fresh.recipe_sha and a.radii2==fresh.radii2 and a.model_sha!=fresh.model_sha
    assert all(x.path_stream==y.path_stream and x.decision_sha!=y.decision_sha for x,y in zip(a.rows,fresh.rows))

def test_observed_quota_and_sparse_exact_stage_parity():
    from .sparse_triangle_stream import decode_sparse_triangle_stream
    b,z,r=setup();ns=b._owner.namespace
    pos=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],radius_from=r[3],slack=.01),))
    kw=dict(namespace=ns,spec=z,positive=pos,candidates=r[4:],budgets=(4,12,24),budget_basis='observed')
    a=observed_progressive_mixed_intersection(b,**kw,stream_codec='dense')
    s=observed_progressive_mixed_intersection(b,**kw,stream_codec='sparse')
    assert a.source_calls==s.source_calls and a.source_bytes==s.source_bytes and a.model_sha==s.model_sha
    assert a.recipe_sha!=s.recipe_sha
    for x,y in zip(a.rows,s.rows):
        assert x.source==y.source and x.stages==y.stages and x.decision_sha!=y.decision_sha
        assert decode_triangle_prefix_stream(x.path_stream)==decode_sparse_triangle_stream(y.path_stream)
        assert all(stage.logical_bits<=stage.effective_budget<=stage.budget for stage in x.stages)
    assert a.rows[0].stages[-1].effective_budget==12
