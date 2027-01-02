from dataclasses import replace
import pytest
from ..hkb.body import KnowledgeBody
from .role_batch_fixture import world_batch
from .role_refinement import refine_roles
from .role_refinement_batch import RoleBatchRequest,refine_role_batch

def test_exact_batch_actual_union_and_logical_counts():
    b,z,centers=world_batch();ns=b._owner.namespace;before=b.dumps()
    for policy in ('best_first','fixed'):
        req=tuple(RoleBatchRequest(x,39,policy)for x in z)
        batch=refine_role_batch(b,namespace=ns,requests=req)
        serial=tuple(refine_roles(b,namespace=ns,blocks=x,budget=39,policy=policy,engine='prepared')for x in z)
        assert batch.results==serial and batch.actual_calls<batch.logical_calls
        assert batch.logical_calls==sum(r.hkb_calls for r in serial)
        assert batch.actual_receipt_bytes<batch.logical_receipt_bytes
        if policy=='fixed':assert batch.actual_calls==3*(12+4)
        assert all(r.separated_candidate==blocks[0].candidates[i].anchor for r,blocks,i in zip(batch.results,z,centers,strict=True))
        assert not batch.execution_permitted and b.dumps()==before

def test_source_revision_and_different_expected_identity_are_local():
    b,z,_=world_batch();ns=b._owner.namespace
    req=tuple(RoleBatchRequest(x,39,'fixed')for x in z)
    a=refine_role_batch(b,namespace=ns,requests=req)
    f=b.read(z[0][0].query.packet);b.revoke(f.pins[0]);y=refine_role_batch(b,namespace=ns,requests=req)
    assert y.results[0].status=='unqualified_query'and y.results[1:]==a.results[1:]
    wrong=tuple(replace(block,candidates=(replace(block.candidates[0],identity='wrong'),*block.candidates[1:]))for block in z[2])
    bad=refine_role_batch(b,namespace=ns,requests=(req[1],RoleBatchRequest(wrong,39,'fixed')))
    assert bad.results[0]==y.results[1]and bad.results[1].status=='partial_scope'
    assert bad.results[1].separated_candidate is None

def test_all_plans_preflight_before_reads(monkeypatch):
    b,z,_=world_batch();ns=b._owner.namespace
    def forbidden(*args,**kwargs):raise AssertionError('no source read before all preflight')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    with pytest.raises(ValueError):
        refine_role_batch(b,namespace=ns,requests=(RoleBatchRequest(z[0],39),RoleBatchRequest(z[1],1)))
    out=refine_role_batch(b,namespace='foreign',requests=(RoleBatchRequest(z[0],39),RoleBatchRequest(z[1],39)))
    assert out.actual_calls==0 and all(r.status=='foreign_namespace'for r in out.results)
