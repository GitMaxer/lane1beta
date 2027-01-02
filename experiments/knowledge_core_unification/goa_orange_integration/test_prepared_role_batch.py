from dataclasses import replace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query
from .role_batch_fixture import world_batch
from .role_refinement_batch import RoleBatchRequest,refine_role_batch

def test_prepared_union_exact_all_engines_and_local_expectations():
    b,z,_=world_batch();ns=b._owner.namespace;before=b.dumps()
    wrong=tuple(replace(block,candidates=(replace(block.candidates[0],identity='wrong'),*block.candidates[1:]))for block in z[2])
    req=(RoleBatchRequest(z[0],39,'fixed',engine='reference'),RoleBatchRequest(z[1],39,'best_first'),RoleBatchRequest(wrong,39,'fixed'))
    ref=refine_role_batch(b,namespace=ns,requests=req)
    prepared=refine_role_batch(b,namespace=ns,requests=req,engine='prepared_union')
    assert ref==prepared and ref.results[2].status=='partial_scope' and b.dumps()==before
    # A *fresh* read of a corrected query must change only its plan.
    f=b.read(z[0][0].query.packet);b.revoke(f.pins[0]);y=refine_role_batch(b,namespace=ns,requests=req,engine='prepared_union')
    assert y==refine_role_batch(b,namespace=ns,requests=req)
    assert y.results[0].status=='unqualified_query'and y.results[1:]==ref.results[1:]

def test_prepare_aggregate_no_source_and_actual_parse_reduction(monkeypatch):
    b,z,_=world_batch();ns=b._owner.namespace;req=tuple(RoleBatchRequest(x,39,'fixed')for x in z)
    original=Query.parse
    parses=[]
    def count(packet):
        parses.append(packet);return original(packet)
    monkeypatch.setattr(Query,'parse',count)
    r=refine_role_batch(b,namespace=ns,requests=req);n=len(parses);parses.clear()
    p=refine_role_batch(b,namespace=ns,requests=req,engine='prepared_union')
    assert p==r and len(parses)<n
    def forbidden(*args,**kwargs):raise AssertionError('no source access before every plan validates')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    with pytest.raises(ValueError):
        refine_role_batch(b,namespace=ns,requests=(*req,RoleBatchRequest(z[0],1)),engine='prepared_union')
